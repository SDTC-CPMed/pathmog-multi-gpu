"""Optuna search for the Cox survival head.

The classification search stays in ``training.hparam_search``. This module
uses the same two-seed rule: each setting is trained twice, and the lower
validation C-index is the objective. Weight decay is never larger than the
learning rate. Clinical features, copy number, and mutation stay on, as in
the survival trainer.

The label is chosen with the survival endpoint. ``OS`` reads ``OS`` and
``OS.time``. ``PFI`` reads ``PFI`` and ``PFI.time``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader

from core.data_loader import HierarchicalDataset, hierarchical_collate_fn
from core.survival_endpoint import (
    resolve_survival_endpoint,
    survival_endpoint_columns,
)
from models import HierarchicalGNNModel
from training.engine import evaluate, train_one_epoch
from training.fold_train import build_config, load_aligned_patient_ids, set_seed
from training.hparam_search import (
    DEFAULT_MAX_EPOCHS,
    DEFAULT_N_TRIALS,
    DEFAULT_RETRAIN_EPOCHS,
    DEFAULT_RETRAIN_PATIENCE,
    DEFAULT_TRIAL_PATIENCE,
    DEFAULT_VAL_SIZE,
    FROZEN_GNN_WIDTHS,
    N_OBJECTIVE_SEEDS,
    _load_optuna,
    _silence_dataset_prints,
    _write_json,
    batch_size_choices,
    create_study,
    lower_finite,
    objective_seeds,
    resolve_artifact_paths,
    resolve_holdout_split,
    worse_seed_record,
)
from training.splits import grouped_train_val_test_split
from training.verbosity import log

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SURVIVAL_OBJECTIVE_NAME = "min_val_c_index"
DEFAULT_SURVIVAL_MAX_BATCH_SIZE = 32
_CATEGORICAL_DTYPES = ["object", "string", "category"]
_SURVIVAL_HOLDOUT_KEYS = (
    "train_patient_ids",
    "val_patient_ids",
    "test_patient_ids",
)


def suggest_survival_trial_params(trial: Any, max_batch_size: int) -> Dict[str, Any]:
    """Sample one Cox trial. Class weight is not a survival parameter.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Active trial, or a test stand-in with ``suggest_float`` and
        ``suggest_categorical``.
    max_batch_size : int
        Inclusive cap passed to ``batch_size_choices``.

    Returns
    -------
    dict
        ``lr``, ``wd_over_lr``, ``weight_decay``, ``dropout``, and
        ``batch_size``. ``weight_decay`` is at most ``lr``.
    """
    learning_rate = float(trial.suggest_float("lr", 1e-5, 1e-3, log=True))
    wd_over_lr = float(trial.suggest_float("wd_over_lr", 1e-3, 1.0, log=True))
    return {
        "lr": learning_rate,
        "wd_over_lr": wd_over_lr,
        "weight_decay": min(learning_rate * wd_over_lr, learning_rate),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "batch_size": trial.suggest_categorical(
            "batch_size", batch_size_choices(max_batch_size)
        ),
    }


def apply_survival_trial_params(
    config: Dict[str, Any],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Copy a survival config and set the searched Cox hyperparameters.

    Parameters
    ----------
    config : dict
        Base config from ``build_config(..., task="survival")``.
    params : dict
        Keys ``lr``, ``weight_decay``, ``dropout``, and ``batch_size``.

    Returns
    -------
    dict
        Independent config. The input dict is not modified.
    """
    if config.get("task") != "survival":
        raise ValueError(
            "Cox hyperparameter search requires task='survival'. "
            f"Got task={config.get('task')!r}."
        )
    updated = copy.deepcopy(config)
    for key, value in FROZEN_GNN_WIDTHS.items():
        if key in params and params[key] != value:
            raise ValueError(f"Refusing to change frozen width {key}")
        updated["model_params"][key] = value
    dropout = float(params["dropout"])
    if not np.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")
    batch_size = int(params["batch_size"])
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    weight_decay = float(params["weight_decay"])
    if not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
    learning_rate = float(params["lr"])
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(f"lr must be positive and finite, got {learning_rate}")
    if weight_decay > learning_rate:
        raise ValueError(
            "weight_decay must be <= lr so a bad random start can still move, "
            f"got weight_decay={weight_decay} lr={learning_rate}"
        )
    updated["lr"] = learning_rate
    updated["weight_decay"] = weight_decay
    updated["batch_size"] = batch_size
    updated["model_params"]["dropout_rate"] = dropout
    updated["model_params"]["task"] = "survival"
    return updated


def make_survival_holdout(
    patient_ids: Sequence[str],
    events: Sequence[float],
    val_size: float = DEFAULT_VAL_SIZE,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split patients into train, validation, and test, stratified by event.

    Each patient is its own group. Every split must contain both an event
    and a censored patient, otherwise the C-index is not defined.

    Parameters
    ----------
    patient_ids : sequence of str
        Patient ids with a graph and a valid endpoint.
    events : sequence of float
        Event indicator aligned with ``patient_ids``.
    val_size : float, default=0.2
        Fraction held out for validation, and again for the untouched test
        split.
    seed : int, default=42
        Split seed. Validation uses ``seed + 1``, matching the
        classification holdout.

    Returns
    -------
    train_ids, val_ids, test_ids : np.ndarray
        Patient ids.
    """
    ids = [str(patient_id) for patient_id in patient_ids]
    return grouped_train_val_test_split(
        ids,
        ids,
        events,
        val_size=float(val_size),
        test_size=float(val_size),
        random_state=int(seed),
    )


def fit_clinical_preprocessor(train_clinical_df: pd.DataFrame) -> ColumnTransformer:
    """Fit the survival clinical transform on the training patients only.

    Numeric columns are median-imputed and scaled. Object, pandas string,
    and category columns are imputed and one-hot encoded. The same split of
    columns is used by ``train_one_fold``.
    """
    numeric_features = train_clinical_df.select_dtypes(include=np.number).columns.tolist()
    categorical_features = train_clinical_df.select_dtypes(
        include=_CATEGORICAL_DTYPES
    ).columns.tolist()
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            )
        )
    if not transformers:
        raise ValueError("Clinical table has no numeric or categorical columns")
    preprocessor = ColumnTransformer(transformers=transformers, remainder="passthrough")
    preprocessor.fit(train_clinical_df)
    return preprocessor


def _feature_dict(preprocessor: ColumnTransformer, clinical_df: pd.DataFrame, patient_ids: Sequence[str]):
    features = preprocessor.transform(clinical_df.loc[list(patient_ids)])
    return {str(patient_id): row for patient_id, row in zip(patient_ids, features)}


def train_survival_holdout(
    config: Dict[str, Any],
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    survival_df: pd.DataFrame,
    clinical_df: pd.DataFrame,
    device: torch.device,
    *,
    verbosity: int = 1,
    num_workers: int = 0,
    run_dir: Optional[Path] = None,
    test_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Train one Cox holdout and return the best validation C-index.

    Early stopping watches validation C-index. The best tracker starts at
    NaN, so a missing score cannot beat a real one. Clinical features are
    fit on the training patients and then applied to validation and test.

    Parameters
    ----------
    config : dict
        Survival config, including ``endpoint``, ``lr``, ``weight_decay``,
        ``batch_size``, and ``model_params['dropout_rate']``.
    train_ids, val_ids : sequence of str
        Patient ids.
    survival_df, clinical_df : pandas.DataFrame
        Tables indexed by patient id.
    device : torch.device
        CPU or one CUDA device.
    verbosity : int, default=1
        Logging level.
    num_workers : int, default=0
        DataLoader workers.
    run_dir : pathlib.Path, optional
        When set, the best weights are written to ``best_model.pt``.
    test_ids : sequence of str, optional
        Untouched patient split. Scored once after training.

    Returns
    -------
    dict
        ``val_c_index``, ``val_auc``, and ``best_epoch``. Test keys are
        included only when ``test_ids`` is set.
    """
    if config.get("task") != "survival":
        raise ValueError("train_survival_holdout requires task='survival'")
    for key, value in FROZEN_GNN_WIDTHS.items():
        if config["model_params"].get(key) != value:
            raise RuntimeError(
                f"Frozen width {key} must stay {value}, "
                f"found {config['model_params'].get(key)!r}"
            )

    train_ids = [str(patient_id) for patient_id in train_ids]
    val_ids = [str(patient_id) for patient_id in val_ids]
    test_id_list = (
        None if test_ids is None else [str(patient_id) for patient_id in test_ids]
    )
    if not train_ids or not val_ids:
        raise ValueError("Survival holdout needs non-empty train and validation ids")
    if test_id_list is not None and not test_id_list:
        raise ValueError("test_ids was set but empty")

    endpoint = resolve_survival_endpoint(config.get("endpoint"))
    preprocessor = fit_clinical_preprocessor(clinical_df.loc[train_ids])
    train_features = _feature_dict(preprocessor, clinical_df, train_ids)
    val_features = _feature_dict(preprocessor, clinical_df, val_ids)

    with _silence_dataset_prints(verbosity):
        train_dataset = HierarchicalDataset(
            config["data_path"],
            train_ids,
            survival_df,
            train_features,
            endpoint=endpoint,
        )
        val_dataset = HierarchicalDataset(
            config["data_path"],
            val_ids,
            survival_df,
            val_features,
            endpoint=endpoint,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        collate_fn=hierarchical_collate_fn,
        num_workers=int(num_workers),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        collate_fn=hierarchical_collate_fn,
        num_workers=int(num_workers),
    )

    first_package = train_dataset[0]
    if not first_package.get("intra_pathway_graphs"):
        raise ValueError(f"Patient {train_ids[0]} has no intra_pathway_graphs")
    metadata = first_package["intra_pathway_graphs"][0].metadata()
    clinical_in_features = int(np.asarray(train_features[train_ids[0]]).shape[-1])

    model = HierarchicalGNNModel(
        metadata=metadata,
        clinical_in_features=clinical_in_features,
        **config["model_params"],
    ).to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    amp_mode = (config.get("amp") or "off").lower()
    scaler = (
        torch.amp.GradScaler("cuda")
        if amp_mode == "fp16" and device.type == "cuda"
        else None
    )

    best_val_c_index = float("nan")
    best_val_auc = float("nan")
    best_epoch = -1
    early_stopping_counter = 0
    best_state = None
    epochs = int(config["epochs"])
    patience = int(config["early_stopping"]["patience"])
    min_delta = float(config["early_stopping"]["min_delta"])

    for epoch in range(epochs):
        train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config["accumulation_steps"],
            verbosity=verbosity,
            amp=amp_mode,
            scaler=scaler,
            task="survival",
        )
        val_results = evaluate(
            model,
            val_loader,
            device,
            verbosity=verbosity,
            amp=amp_mode,
            task="survival",
        )
        val_c_index = float(val_results["c_index"])
        val_auc = float(val_results.get("auc", float("nan")))
        log(
            verbosity,
            f"Epoch {epoch + 1:03d}/{epochs:03d} | "
            f"Val C-index: {val_c_index:.4f} | Val AUC: {val_auc:.4f}",
            min_level=1,
        )

        if not np.isfinite(val_c_index):
            improved = False
        elif not np.isfinite(best_val_c_index):
            improved = True
        else:
            improved = val_c_index > best_val_c_index + min_delta
        if improved:
            best_val_c_index = val_c_index
            best_val_auc = val_auc
            best_epoch = epoch + 1
            early_stopping_counter = 0
            if run_dir is not None or test_id_list is not None:
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= patience:
                log(
                    verbosity,
                    f"Early stopping at epoch {epoch + 1} "
                    f"(best val C-index={best_val_c_index:.4f})",
                    min_level=0,
                )
                break

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        if best_state is None:
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        torch.save(best_state, run_dir / "best_model.pt")

    metrics: Dict[str, Any] = {
        "val_c_index": float(best_val_c_index),
        "val_auc": float(best_val_auc),
        "best_epoch": int(best_epoch),
    }
    if test_id_list is not None:
        if best_state is not None:
            model.load_state_dict(best_state)
        test_features = _feature_dict(preprocessor, clinical_df, test_id_list)
        with _silence_dataset_prints(verbosity):
            test_dataset = HierarchicalDataset(
                config["data_path"],
                test_id_list,
                survival_df,
                test_features,
                endpoint=endpoint,
            )
        test_loader = DataLoader(
            test_dataset,
            batch_size=int(config["batch_size"]),
            shuffle=False,
            collate_fn=hierarchical_collate_fn,
            num_workers=int(num_workers),
        )
        test_results = evaluate(
            model,
            test_loader,
            device,
            verbosity=verbosity,
            amp=amp_mode,
            task="survival",
        )
        metrics["test_c_index"] = float(test_results["c_index"])
        metrics["test_auc"] = float(test_results.get("auc", float("nan")))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def _survival_base_config(
    dataset: str,
    endpoint: str,
    seed: int,
    epochs: int,
    patience: int,
    accumulation_steps: int,
    amp: str,
    output_dir: Path,
) -> Dict[str, Any]:
    """Build a survival config and freeze GNN widths."""
    config = build_config(
        str(_PACKAGE_ROOT),
        dataset,
        seed=seed,
        epochs=epochs,
        batch_size=DEFAULT_SURVIVAL_MAX_BATCH_SIZE,
        lr=1e-4,
        n_folds=2,
        patience=patience,
        output_suffix="hpo",
        task="survival",
        accumulation_steps=accumulation_steps,
        amp=amp,
        endpoint=endpoint,
    )
    config["output_dir"] = str(output_dir)
    for key, value in FROZEN_GNN_WIDTHS.items():
        actual = config["model_params"].get(key)
        if actual != value:
            raise RuntimeError(
                f"Frozen width {key} is {value}, but build_config produced {actual}."
            )
    return config


def run_survival_search(
    dataset: str,
    output_dir: Path,
    *,
    endpoint: str = "OS",
    study_db: Optional[str] = None,
    best_params: Optional[str] = None,
    n_trials: int = DEFAULT_N_TRIALS,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_TRIAL_PATIENCE,
    retrain_epochs: int = DEFAULT_RETRAIN_EPOCHS,
    retrain_patience: int = DEFAULT_RETRAIN_PATIENCE,
    max_batch_size: int = DEFAULT_SURVIVAL_MAX_BATCH_SIZE,
    val_size: float = DEFAULT_VAL_SIZE,
    seed: int = 42,
    accumulation_steps: int = 4,
    amp: str = "off",
    num_workers: int = 0,
    device: Optional[str] = None,
    skip_retrain: bool = False,
    verbosity: int = 1,
) -> Dict[str, Any]:
    """Search Cox hyperparameters by the lower of two validation C-indices.

    Parameters
    ----------
    dataset : str
        TCGA cohort with prepared survival graphs under ``data/processed``.
    output_dir : pathlib.Path
        Run directory for the holdout, study, and retrain.
    endpoint : str, default="OS"
        ``OS`` or ``PFI``.
    skip_retrain : bool, default=False
        Write ``best_params.json`` without the long retrain.

    Returns
    -------
    dict
        Payload written to ``best_params.json``. ``objective`` is
        ``min_val_c_index``.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if max_epochs < 1 or retrain_epochs < 1:
        raise ValueError("max_epochs and retrain_epochs must be >= 1")
    if patience < 1 or retrain_patience < 1:
        raise ValueError("patience must be >= 1")
    batch_size_choices(max_batch_size)
    if not 0.0 < float(val_size) < 1.0:
        raise ValueError(f"val_size must be between 0 and 1, got {val_size}")

    endpoint = resolve_survival_endpoint(endpoint)
    dataset_name = str(dataset).strip().upper()
    output_dir = Path(output_dir).expanduser().resolve()
    study_path, params_path = resolve_artifact_paths(output_dir, study_db, best_params)
    if device:
        torch_device = torch.device(device)
    else:
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    config = _survival_base_config(
        dataset=dataset_name,
        endpoint=endpoint,
        seed=seed,
        epochs=max_epochs,
        patience=patience,
        accumulation_steps=accumulation_steps,
        amp=amp,
        output_dir=output_dir,
    )
    patient_ids, survival_df, clinical_df = load_aligned_patient_ids(config)
    event_column, _time_column = survival_endpoint_columns(endpoint)
    events = survival_df.loc[list(patient_ids), event_column].to_numpy(
        dtype=float, na_value=np.nan
    )
    if set(np.unique(events[np.isfinite(events)])) != {0.0, 1.0} or not np.isfinite(events).all():
        raise ValueError(
            f"Cox search for {endpoint} needs both events and censored patients. "
            f"Found event values {sorted(set(events.tolist()))}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    def _build_split() -> Dict[str, List[str]]:
        train_ids, val_ids, test_ids = make_survival_holdout(
            [str(patient_id) for patient_id in patient_ids],
            events,
            val_size=val_size,
            seed=seed,
        )
        return {
            "train_patient_ids": [str(patient_id) for patient_id in train_ids.tolist()],
            "val_patient_ids": [str(patient_id) for patient_id in val_ids.tolist()],
            "test_patient_ids": [str(patient_id) for patient_id in test_ids.tolist()],
        }

    holdout_payload = resolve_holdout_split(
        output_dir,
        study_path,
        seed=seed,
        val_size=val_size,
        max_batch_size=max_batch_size,
        objective=SURVIVAL_OBJECTIVE_NAME,
        n_objective_seeds=N_OBJECTIVE_SEEDS,
        build_split=_build_split,
        required_keys=_SURVIVAL_HOLDOUT_KEYS,
        expected_fields={
            "task": "survival",
            "endpoint": endpoint,
            "dataset": dataset_name,
        },
    )
    train_list = [str(patient_id) for patient_id in holdout_payload["train_patient_ids"]]
    val_list = [str(patient_id) for patient_id in holdout_payload["val_patient_ids"]]
    test_list = [str(patient_id) for patient_id in holdout_payload["test_patient_ids"]]
    if set(train_list) & set(val_list) or set(train_list) & set(test_list) or set(val_list) & set(test_list):
        raise RuntimeError("Holdout leaked a patient across train, validation, and test")

    log(
        verbosity,
        f"Dataset: {dataset_name} task=survival endpoint={endpoint} "
        f"objective={SURVIVAL_OBJECTIVE_NAME}",
        min_level=0,
    )
    log(verbosity, f"Device: {torch_device}", min_level=0)
    log(
        verbosity,
        f"Holdout: train={len(train_list)} | val={len(val_list)} | "
        f"test={len(test_list)} (not used for selection)",
        min_level=0,
    )
    log(
        verbosity,
        f"Trials: {n_trials} settings x {N_OBJECTIVE_SEEDS} seeds x up to "
        f"{max_epochs} epochs (patience {patience}), then retrain both seeds "
        f"for {retrain_epochs} epochs",
        min_level=0,
    )
    log(verbosity, f"Study: {study_path}", min_level=0)

    optuna = _load_optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = create_study(
        study_path,
        seed=seed,
        study_name=f"{dataset_name.lower()}_{endpoint.lower()}_survival",
    )

    def objective(trial):
        suggested = suggest_survival_trial_params(trial, max_batch_size=max_batch_size)
        resolved = {
            "lr": float(suggested["lr"]),
            "weight_decay": float(suggested["weight_decay"]),
            "dropout": float(suggested["dropout"]),
            "batch_size": int(suggested["batch_size"]),
        }
        trial.set_user_attr("resolved", resolved)
        trial_config = apply_survival_trial_params(config, resolved)
        trial_config["epochs"] = int(max_epochs)
        trial_config["early_stopping"] = {"patience": int(patience), "min_delta": 0.001}
        seeds = objective_seeds(seed, int(trial.number))
        log(
            verbosity,
            f"Trial {trial.number}: lr={resolved['lr']:.3e} "
            f"wd={resolved['weight_decay']:.3e} dropout={resolved['dropout']:.3f} "
            f"batch={resolved['batch_size']} seeds={seeds[0]},{seeds[1]}",
            min_level=0,
        )
        seed_runs: List[Dict[str, Any]] = []
        for seed_value in seeds:
            set_seed(seed_value)
            log(verbosity, f"Trial {trial.number} seed {seed_value}", min_level=0)
            metrics = train_survival_holdout(
                trial_config,
                train_list,
                val_list,
                survival_df,
                clinical_df,
                torch_device,
                verbosity=verbosity,
                num_workers=num_workers,
                run_dir=None,
            )
            seed_runs.append(
                {
                    "seed": int(seed_value),
                    "val_c_index": float(metrics["val_c_index"]),
                    "val_auc": metrics["val_auc"],
                    "best_epoch": metrics["best_epoch"],
                }
            )
            log(
                verbosity,
                f"Trial {trial.number} seed {seed_value} "
                f"val_c_index={float(metrics['val_c_index']):.4f}",
                min_level=0,
            )
        trial.set_user_attr("seed_runs", seed_runs)
        worse = worse_seed_record(seed_runs, score_key="val_c_index")
        trial.set_user_attr("val_auc", worse["val_auc"])
        trial.set_user_attr("best_epoch", worse["best_epoch"])
        c_index = float(worse["val_c_index"])
        if not np.isfinite(c_index):
            trial.set_user_attr("val_c_index_non_finite", True)
            return 0.0
        return c_index

    def _log_finished(study, trial):
        if trial.value is None:
            log(
                verbosity,
                f"Trial {trial.number} finished with state {trial.state.name}",
                min_level=0,
            )
            return
        log(
            verbosity,
            f"Trial {trial.number} {SURVIVAL_OBJECTIVE_NAME}={float(trial.value):.4f}",
            min_level=0,
        )

    study.optimize(objective, n_trials=int(n_trials), callbacks=[_log_finished])

    completed = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    ]
    if not completed:
        raise RuntimeError(
            f"No completed Optuna trials in {study_path}. "
            "best_params.json was not written."
        )

    best = study.best_trial
    resolved = dict(best.user_attrs.get("resolved", {}))
    payload: Dict[str, Any] = {
        "dataset": dataset_name,
        "task": "survival",
        "endpoint": endpoint,
        "objective": SURVIVAL_OBJECTIVE_NAME,
        "direction": "maximize",
        "best_value": float(best.value),
        "best_trial": int(best.number),
        "params": dict(best.params),
        "resolved": resolved,
        "frozen_widths": dict(FROZEN_GNN_WIDTHS),
        "val_auc": best.user_attrs.get("val_auc"),
        "seed_runs": best.user_attrs.get("seed_runs"),
        "objective_seeds": list(objective_seeds(seed, int(best.number))),
        "n_trials_completed": len(completed),
        "n_trials": int(n_trials),
        "max_epochs": int(max_epochs),
        "trial_patience": int(patience),
        "retrain_epochs": int(retrain_epochs),
        "retrain_patience": int(retrain_patience),
        "study_db": str(study_path),
        "holdout": {
            "n_train": len(train_list),
            "n_val": len(val_list),
            "n_test": len(test_list),
            "val_size": float(val_size),
        },
        "retrain": None,
    }
    _write_json(params_path, payload)
    log(
        verbosity,
        f"Best trial {best.number}: {SURVIVAL_OBJECTIVE_NAME}={float(best.value):.4f}",
        min_level=0,
    )
    log(verbosity, f"Wrote {params_path}", min_level=0)

    if skip_retrain:
        return payload

    if "lr" not in resolved:
        raise RuntimeError("Best trial is missing resolved hyperparameters")
    retrain_config = apply_survival_trial_params(config, resolved)
    retrain_config["epochs"] = int(retrain_epochs)
    retrain_config["early_stopping"] = {
        "patience": int(retrain_patience),
        "min_delta": 0.001,
    }
    log(
        verbosity,
        f"Retraining best params for up to {retrain_epochs} epochs "
        f"(patience {retrain_patience}) from both objective seeds",
        min_level=0,
    )
    retrain_runs: List[Dict[str, Any]] = []
    for seed_value in objective_seeds(seed, int(best.number)):
        log(verbosity, f"Retraining seed {seed_value}", min_level=0)
        set_seed(seed_value)
        retrain_dir = output_dir / "retrain" / f"seed_{seed_value}"
        retrain_metrics = train_survival_holdout(
            retrain_config,
            train_list,
            val_list,
            survival_df,
            clinical_df,
            torch_device,
            verbosity=verbosity,
            num_workers=num_workers,
            run_dir=retrain_dir,
            test_ids=test_list,
        )
        retrain_runs.append(
            {
                "seed": int(seed_value),
                "val_c_index": retrain_metrics["val_c_index"],
                "val_auc": retrain_metrics["val_auc"],
                "test_c_index": retrain_metrics["test_c_index"],
                "test_auc": retrain_metrics["test_auc"],
                "best_epoch": retrain_metrics["best_epoch"],
                "checkpoint": str(retrain_dir / "best_model.pt"),
            }
        )
        log(
            verbosity,
            f"Retrain seed {seed_value} val C-index={retrain_metrics['val_c_index']:.4f} "
            f"test C-index={retrain_metrics['test_c_index']:.4f}",
            min_level=0,
        )
    worse_retrain = worse_seed_record(retrain_runs, score_key="val_c_index")
    min_test_c_index = lower_finite(retrain_runs, "test_c_index")
    payload["retrain"] = {
        "seeds": retrain_runs,
        "min_val_c_index": worse_retrain["val_c_index"],
        "min_test_c_index": min_test_c_index,
        "worst_val_seed_test_c_index": worse_retrain["test_c_index"],
        "epochs": int(retrain_epochs),
        "patience": int(retrain_patience),
        "selection_holdout_note": (
            "val_c_index is validation on the same patient holdout used to "
            "choose hyperparameters. It is not an unbiased test metric. "
            "min_val_c_index is the lower of the two seeds."
        ),
        "test_note": (
            "test_c_index is a patient split excluded from hyperparameter "
            "selection. Early stopping still used the selection holdout. "
            "min_test_c_index is the lower finite test C-index across seeds. "
            "worst_val_seed_test_c_index is the test score of the seed with "
            "the lower validation C-index."
        ),
    }
    _write_json(params_path, payload)
    log(
        verbosity,
        f"Retrain {SURVIVAL_OBJECTIVE_NAME}={float(worse_retrain['val_c_index']):.4f} "
        f"min test C-index={float(min_test_c_index):.4f}",
        min_level=0,
    )
    return payload
