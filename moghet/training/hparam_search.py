#!/usr/bin/env python
"""Optuna search for the classification head and the Cox survival head.

Cox survival stays the default trainer. This module is optional: nothing
under ``training.train`` or ``training.train_multi_gpu`` imports it, and
Optuna is imported only when a search actually starts. The default search
task is classification. ``--task survival`` runs the Cox search in
``training.survival_hparam_search``.

The objective is the lower validation AUROC of two seeds on one
donor-grouped selection holdout. A setting that scores well from only one
random start therefore loses. AUPRC and balanced accuracy are recorded and
are not the objective. GNN widths stay at the survival-backbone defaults.
The search covers learning rate, weight decay, dropout, a positive-class
weight, and batch size. Weight decay is sampled as a fraction of the
learning rate and is never larger than that rate.

Each setting is trained twice for ``--max-epochs`` with early stopping on
validation AUROC. The default is 12 settings, which is about the same
training as 20 single-seed trials. The retrain repeats both seeds of the
winning setting for ``--retrain-epochs``. A separate donor-grouped test
split, never used to choose hyperparameters, is scored for each seed and
stored as ``test_auroc``.

Run from the ``moghet/`` directory, after
``python -m data_processing.prepare_classification --dataset BRCA``::

    python -m training.hparam_search --dataset BRCA \\
        --output-dir /path/to/brca_cls_hpo \\
        --n-trials 12 --max-epochs 15 --retrain-epochs 200

``study.db`` and ``best_params.json`` are written under ``--output-dir``,
or at ``--study-db`` and ``--best-params`` when those paths are set.
Clinical features are not fed to the model: the classification dataset
replaces them with a ``[1, 1]`` zero placeholder.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

_CURRENT_DIR = Path(__file__).resolve().parent
_PACKAGE_ROOT = _CURRENT_DIR.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from core.data_loader import ClassificationDataset, hierarchical_collate_fn
from core.survival_endpoint import (
    resolve_survival_endpoint,
    supported_survival_endpoints,
)
from models import HierarchicalGNNModel
from training.engine import evaluate, train_one_epoch
from training.fold_train import build_config, load_classification_samples, set_seed
from training.loss import bce_pos_weight_from_labels
from training.splits import grouped_train_test_split, grouped_train_val_test_split
from training.verbosity import log, parse_verbosity


# Widths copied from build_config. Trials must not change them.
FROZEN_GNN_WIDTHS = {
    "pathway_embedding_dim": 8,
    "gnn_hidden_channels": 64,
    "pathway_out_channels": 128,
    "intra_attention_hidden_channels": 128,
    "inter_attention_hidden_channels": 128,
    "clinical_hidden_channels": 32,
    "final_hidden_channels": 64,
}

# Short trials, then a full retrain. Retrain epochs and patience match
# training.train's defaults (200 and 20). The plan leaves the integers to
# these CLI flags rather than hardcoding a cluster job.
DEFAULT_N_TRIALS = 12
N_OBJECTIVE_SEEDS = 2
DEFAULT_MAX_EPOCHS = 15
DEFAULT_TRIAL_PATIENCE = 5
DEFAULT_RETRAIN_EPOCHS = 200
DEFAULT_RETRAIN_PATIENCE = 20
DEFAULT_MAX_BATCH_SIZE = 16
DEFAULT_VAL_SIZE = 0.2
DEFAULT_PRUNER_STARTUP_TRIALS = 5
DEFAULT_PRUNER_WARMUP_STEPS = 3

_BATCH_SIZE_GRID = (4, 8, 16, 32)
_POS_WEIGHT_MODES = ("off", "balanced", "scaled")
_DATASETS = (
    "BRCA", "LUAD", "COAD", "GBM", "KIRC", "LIHC", "LUNG", "OV", "SKCM",
    "LUSC", "STAD", "UCEC", "HNSC", "PAAD", "LGG", "PRAD",
)
OBJECTIVE_NAME = "min_val_auroc"


def objective_seeds(base_seed: int, trial_number: int) -> Tuple[int, int]:
    """Return the two training seeds for one Optuna setting.

    The pair is ``base + 2 * trial`` and the next integer. The retrain of
    the winning trial uses this same pair, so the reported score is not
    tied to a start the retrain never repeats.

    Parameters
    ----------
    base_seed : int
        Study seed from the CLI.
    trial_number : int
        Optuna trial number, starting at 0.

    Returns
    -------
    tuple of int
        Two distinct seeds.
    """
    first = int(base_seed) + N_OBJECTIVE_SEEDS * int(trial_number)
    return first, first + 1


def worse_seed_record(
    records: Sequence[Dict[str, Any]],
    score_key: str = "val_auroc",
) -> Dict[str, Any]:
    """Return the seed record with the lower finite validation score.

    A non-finite score is worse than every finite score, including 0.

    Parameters
    ----------
    records : sequence of dict
        Each record has ``score_key``. Classification uses ``val_auroc``.
        The Cox search uses ``val_c_index``.
    score_key : str, default="val_auroc"
        Validation metric stored on each seed record.

    Returns
    -------
    dict
        One of ``records``.
    """
    if not records:
        raise ValueError("worse_seed_record requires at least one seed record")

    def _score(record: Dict[str, Any]) -> float:
        value = float(record[score_key])
        if not np.isfinite(value):
            return -np.inf
        return value

    return min(records, key=_score)


def lower_finite(records: Sequence[Dict[str, Any]], key: str) -> float:
    """Return the lower finite value of ``key``, or NaN when none are finite.

    Parameters
    ----------
    records : sequence of dict
        Seed records from a retrain.
    key : str
        Metric name, for example ``test_auroc``.

    Returns
    -------
    float
        The minimum finite value.
    """
    finite = []
    for record in records:
        value = float(record[key])
        if np.isfinite(value):
            finite.append(value)
    if not finite:
        return float("nan")
    return min(finite)


def batch_size_choices(max_batch_size: int) -> List[int]:
    """Powers of two at or below ``max_batch_size``.

    Parameters
    ----------
    max_batch_size : int
        Largest batch Optuna may try. Must be at least 1.

    Returns
    -------
    list of int
        Subset of ``(4, 8, 16, 32)``. If the cap is below 4, the cap itself
        is the only choice.
    """
    cap = int(max_batch_size)
    if cap < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
    choices = [size for size in _BATCH_SIZE_GRID if size <= cap]
    if not choices:
        return [cap]
    return choices


def suggest_trial_params(trial: Any, max_batch_size: int) -> Dict[str, Any]:
    """Sample one classification trial. Architecture widths are not sampled.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Active Optuna trial. Any object with ``suggest_float`` and
        ``suggest_categorical`` is accepted so tests can fake a trial.
    max_batch_size : int
        Inclusive cap passed to ``batch_size_choices``.

    Returns
    -------
    dict
        ``lr``, ``wd_over_lr``, ``weight_decay``, ``dropout``, ``batch_size``,
        ``pos_weight_mode``, and ``pos_weight_scale``.
        ``weight_decay`` is ``lr * wd_over_lr`` and is at most ``lr``.
        ``pos_weight_scale`` is sampled only when the mode is ``scaled``.
        Otherwise it is 1 and is not an Optuna dimension.
    """
    mode = trial.suggest_categorical("pos_weight_mode", list(_POS_WEIGHT_MODES))
    if mode == "scaled":
        scale = trial.suggest_float("pos_weight_scale", 0.25, 4.0, log=True)
    else:
        scale = 1.0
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
        "pos_weight_mode": mode,
        "pos_weight_scale": scale,
    }


def resolve_pos_weight(mode: str, scale: float, labels: Sequence[float]) -> float:
    """Turn a searched mode into the BCE ``pos_weight``.

    ``off`` uses 1 (no class reweighting). ``balanced`` uses
    ``n_negative / n_positive`` on the training split. ``scaled`` multiplies
    that ratio by ``scale``. The positive class is the tumor label.

    Parameters
    ----------
    mode : str
        One of ``off``, ``balanced``, ``scaled``.
    scale : float
        Multiplier used only when ``mode`` is ``scaled``.
    labels : sequence of float
        Training-split labels. Values >= 0.5 are the positive class.

    Returns
    -------
    float
        Positive finite weight for ``bce_logits_loss``.
    """
    mode_name = str(mode)
    if mode_name == "off":
        return 1.0
    balanced = float(bce_pos_weight_from_labels(labels))
    if mode_name == "balanced":
        weight = balanced
    elif mode_name == "scaled":
        weight = float(scale) * balanced
    else:
        raise ValueError(
            f"Unknown pos_weight mode {mode!r}. Expected one of: {', '.join(_POS_WEIGHT_MODES)}."
        )
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError(f"Resolved pos_weight must be positive and finite, got {weight}")
    return float(weight)


def apply_trial_params(
    config: Dict[str, Any],
    params: Dict[str, Any],
    pos_weight: float,
) -> Dict[str, Any]:
    """Copy ``config`` and set the searched classification hyperparameters.

    GNN widths are forced back to ``FROZEN_GNN_WIDTHS``. A trial that tries
    to change one is rejected. ``task`` stays ``classification``.

    Parameters
    ----------
    config : dict
        Base config from ``build_config(..., task="classification")``.
    params : dict
        Keys ``lr``, ``weight_decay``, ``dropout``, and ``batch_size``.
    pos_weight : float
        Absolute BCE positive-class weight for this trial.

    Returns
    -------
    dict
        Independent config. The input dict is not modified.
    """
    if config.get("task") != "classification":
        raise ValueError(
            "Hyperparameter search is only defined for task='classification'. "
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
    resolved_weight = float(pos_weight)
    if not np.isfinite(resolved_weight) or resolved_weight <= 0:
        raise ValueError(f"pos_weight must be positive and finite, got {pos_weight}")

    updated["lr"] = learning_rate
    updated["weight_decay"] = weight_decay
    updated["batch_size"] = batch_size
    updated["pos_weight"] = resolved_weight
    updated["model_params"]["dropout_rate"] = dropout
    updated["model_params"]["task"] = "classification"
    return updated


def default_output_dir(
    dataset: str,
    package_root: Optional[Path] = None,
    cls_dirname: Optional[str] = None,
    task: str = "classification",
    endpoint: str = "OS",
) -> Path:
    """Return the default Optuna run directory.

    Parameters
    ----------
    dataset : str
        TCGA cohort code, for example ``BRCA``.
    package_root : pathlib.Path, optional
        Directory that contains ``training/``. Defaults to this package.
    cls_dirname : str, optional
        Classification directory under ``data/processed``. When set, the
        default is ``results/<cls_dirname>_hpo`` so a GTEx search does not
        write into ``<dataset>_cls_hpo``.
    task : str, default="classification"
        ``classification`` keeps the current directory names. ``survival``
        writes ``results/<dataset>_<endpoint>_hpo``.
    endpoint : str, default="OS"
        Survival endpoint used only when ``task`` is ``survival``.

    Returns
    -------
    pathlib.Path
        ``<moghet>/results/<dataset>_cls_hpo``, or
        ``<moghet>/results/<cls_dirname>_hpo`` when ``cls_dirname`` is set.
        A survival search uses ``<dataset>_<endpoint>_hpo``.
    """
    root = _PACKAGE_ROOT if package_root is None else Path(package_root)
    task_name = str(task).strip().lower()
    if task_name not in {"classification", "survival"}:
        raise ValueError(
            f"Unknown search task {task!r}. Expected classification or survival."
        )
    if task_name == "survival":
        if cls_dirname is not None:
            raise ValueError(
                "cls_dirname selects a classification directory and cannot be "
                "used with task='survival'."
            )
        endpoint_name = resolve_survival_endpoint(endpoint).lower()
        return root / "results" / f"{dataset.strip().lower()}_{endpoint_name}_hpo"
    if cls_dirname is not None and str(cls_dirname).strip():
        name = str(cls_dirname).strip().lower()
        return root / "results" / f"{name}_hpo"
    return root / "results" / f"{dataset.strip().lower()}_cls_hpo"


def resolve_artifact_paths(
    output_dir: Path,
    study_db: Optional[str] = None,
    best_params: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Resolve ``study.db`` and ``best_params.json`` from CLI paths.

    Parameters
    ----------
    output_dir : pathlib.Path
        Run directory. Relative paths are resolved from the current working
        directory, not from a fixed cluster location.
    study_db : str, optional
        Override for the Optuna sqlite file. Default ``<output_dir>/study.db``.
    best_params : str, optional
        Override for the JSON summary. Default ``<output_dir>/best_params.json``.

    Returns
    -------
    study_path, params_path : pathlib.Path
        Absolute paths. Parent directories are not created here.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    study_path = (
        Path(study_db).expanduser().resolve()
        if study_db
        else output_dir / "study.db"
    )
    params_path = (
        Path(best_params).expanduser().resolve()
        if best_params
        else output_dir / "best_params.json"
    )
    return study_path, params_path


def make_patient_grouped_holdout(
    sample_ids: Sequence[str],
    patient_ids: Sequence[str],
    labels: Sequence[float],
    val_size: float = DEFAULT_VAL_SIZE,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hold out whole donors for the validation objective.

    Parameters
    ----------
    sample_ids : sequence of str
        Graph keys (sample barcodes).
    patient_ids : sequence of str
        Donor id for each sample. A donor is never in both arrays.
    labels : sequence of float
        Binary label for each sample. Both classes are kept on each side.
    val_size : float, default=0.2
        Fraction passed to ``grouped_train_test_split`` as the holdout.
    seed : int, default=42
        Shuffle seed.

    Returns
    -------
    train_ids, val_ids : np.ndarray
        Sample ids.
    """
    if not 0.0 < float(val_size) < 1.0:
        raise ValueError(f"val_size must be between 0 and 1, got {val_size}")
    return grouped_train_test_split(
        sample_ids,
        patient_ids,
        labels,
        test_size=float(val_size),
        random_state=int(seed),
    )


def _load_optuna():
    """Import Optuna at call time so survival imports do not need it."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "Optuna is required for classification hyperparameter search. "
            "Install dependencies from requirements.txt (optuna>=3.6.0)."
        ) from exc
    return optuna


def _sqlite_url(path: Path) -> str:
    """Build a sqlite URL for an absolute path."""
    resolved = Path(path).expanduser().resolve()
    return "sqlite:///" + resolved.as_posix()


def create_study(
    study_db: Path,
    seed: int,
    study_name: str = "classification_hpo",
    n_startup_trials: int = DEFAULT_PRUNER_STARTUP_TRIALS,
    n_warmup_steps: int = DEFAULT_PRUNER_WARMUP_STEPS,
):
    """Create or reload a study that maximizes the lower validation AUROC.

    The sampler is TPE. Both seeds of a setting run to completion, so the
    study uses a no-op pruner. The startup and warmup arguments are kept
    for callers and are not applied. Storage is the sqlite file at
    ``study_db``.

    Parameters
    ----------
    study_db : pathlib.Path
        Sqlite path from the CLI.
    seed : int
        Seed for ``TPESampler``.
    study_name : str, default="classification_hpo"
        Study name inside the sqlite file.
    n_startup_trials : int, default=5
        Completed trials before the median pruner is allowed to prune.
    n_warmup_steps : int, default=3
        Epoch reports to keep before a trial can be pruned.

    Returns
    -------
    optuna.study.Study
        Direction is maximize.
    """
    optuna = _load_optuna()
    study_path = Path(study_db)
    study_path.parent.mkdir(parents=True, exist_ok=True)
    sampler = optuna.samplers.TPESampler(seed=int(seed))
    del n_startup_trials, n_warmup_steps
    pruner = optuna.pruners.NopPruner()
    return optuna.create_study(
        study_name=study_name,
        storage=_sqlite_url(study_path),
        sampler=sampler,
        pruner=pruner,
        direction="maximize",
        load_if_exists=True,
    )


def _silence_dataset_prints(verbosity: int):
    """Match fold training: hide dataset prints unless verbose."""
    if verbosity >= 2:
        return _NullSilence()
    return _StdoutSilence()


class _StdoutSilence:
    def __enter__(self):
        self._stdout = sys.stdout
        self._devnull = open(os.devnull, "w")
        sys.stdout = self._devnull
        return self

    def __exit__(self, exc_type, exc, tb):
        sys.stdout = self._stdout
        self._devnull.close()
        return False


class _NullSilence:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def train_classification_holdout(
    config: Dict[str, Any],
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    labels_df,
    device: torch.device,
    *,
    trial: Any = None,
    verbosity: int = 1,
    num_workers: int = 0,
    run_dir: Optional[Path] = None,
    test_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Train one classification holdout and return validation AUROC.

    Early stopping watches validation AUROC. When ``trial`` is set, each
    epoch is reported to the median pruner. Clinical features come from
    ``ClassificationDataset``, which writes a zero placeholder.

    Parameters
    ----------
    config : dict
        Classification config, including searched ``lr``, ``weight_decay``,
        ``batch_size``, ``pos_weight``, and ``model_params['dropout_rate']``.
    train_ids, val_ids : sequence of str
        Sample ids. Donors must already be disjoint.
    labels_df : pandas.DataFrame
        Columns ``sample_id``, ``patient_id``, and ``label``.
    device : torch.device
        CPU or one CUDA device.
    trial : optuna.trial.Trial, optional
        When set, intermediate validation AUROC is reported.
    verbosity : int, default=1
        Same scale as the survival trainers.
    num_workers : int, default=0
        DataLoader workers.
    run_dir : pathlib.Path, optional
        When set, the best weights are written to ``best_model.pt``.
    test_ids : sequence of str, optional
        Untouched donor split. Scored once after training and not used for
        early stopping or the Optuna objective.

    Returns
    -------
    dict
        ``val_auroc``, ``val_auprc``, ``val_balanced_accuracy``, ``best_epoch``.
        Test keys are included only when ``test_ids`` is set. ``val_auroc``
        is NaN when every epoch was non-finite.
    """
    if config.get("task") != "classification":
        raise ValueError("train_classification_holdout requires task='classification'")
    for key, value in FROZEN_GNN_WIDTHS.items():
        if config["model_params"].get(key) != value:
            raise RuntimeError(
                f"Frozen width {key} must stay {value}, "
                f"found {config['model_params'].get(key)!r}"
            )

    train_ids = [str(sample_id) for sample_id in train_ids]
    val_ids = [str(sample_id) for sample_id in val_ids]
    if not train_ids or not val_ids:
        raise ValueError("Classification holdout needs non-empty train and validation ids")

    indexed = labels_df.set_index("sample_id")
    train_labels = indexed.reindex(train_ids)["label"].to_numpy(dtype=float)
    if config.get("pos_weight") is None:
        pos_weight = bce_pos_weight_from_labels(train_labels)
    else:
        pos_weight = float(config["pos_weight"])

    labels_by_sample = {str(key): float(value) for key, value in indexed["label"].items()}
    donor_by_sample = {
        str(key): str(value) for key, value in indexed["patient_id"].astype(str).items()
    }

    with _silence_dataset_prints(verbosity):
        train_dataset = ClassificationDataset(
            config["data_path"], train_ids, labels_by_sample, donor_by_sample
        )
        val_dataset = ClassificationDataset(
            config["data_path"], val_ids, labels_by_sample, donor_by_sample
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
        raise ValueError(f"Sample {train_ids[0]} has no intra_pathway_graphs")
    metadata = first_package["intra_pathway_graphs"][0].metadata()
    clinical_in_features = int(first_package["clinical_features"].shape[-1])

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

    best_val_auroc = float("nan")
    best_val_auprc = float("nan")
    best_val_balanced_accuracy = float("nan")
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
            task="classification",
            pos_weight=pos_weight,
            amp=amp_mode,
            scaler=scaler,
        )
        val_results = evaluate(
            model,
            val_loader,
            device,
            verbosity=verbosity,
            amp=amp_mode,
            task="classification",
        )
        val_auroc = float(val_results["auroc"])
        val_auprc = float(val_results["auprc"])
        val_balanced_accuracy = float(val_results["balanced_accuracy"])
        log(
            verbosity,
            f"Epoch {epoch + 1:03d}/{epochs:03d} | "
            f"Val AUROC: {val_auroc:.4f} | Val AUPRC: {val_auprc:.4f} | "
            f"Val balanced accuracy: {val_balanced_accuracy:.4f}",
            min_level=1,
        )

        if trial is not None:
            reported = val_auroc if np.isfinite(val_auroc) else 0.0
            trial.report(float(reported), step=epoch + 1)
            if trial.should_prune():
                optuna = _load_optuna()
                raise optuna.TrialPruned()

        if not np.isfinite(val_auroc):
            improved = False
        elif not np.isfinite(best_val_auroc):
            improved = True
        else:
            improved = val_auroc > best_val_auroc + min_delta
        if improved:
            best_val_auroc = val_auroc
            best_val_auprc = val_auprc
            best_val_balanced_accuracy = val_balanced_accuracy
            best_epoch = epoch + 1
            early_stopping_counter = 0
            if run_dir is not None or test_ids:
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= patience:
                log(
                    verbosity,
                    f"Early stopping at epoch {epoch + 1} (best val AUROC={best_val_auroc:.4f})",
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

    test_metrics: Dict[str, float] = {}
    if test_ids:
        test_id_list = [str(sample_id) for sample_id in test_ids]
        if not test_id_list:
            raise ValueError("test_ids was set but empty")
        if best_state is not None:
            model.load_state_dict(best_state)
        with _silence_dataset_prints(verbosity):
            test_dataset = ClassificationDataset(
                config["data_path"], test_id_list, labels_by_sample, donor_by_sample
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
            task="classification",
        )
        test_metrics = {
            "test_auroc": float(test_results["auroc"]),
            "test_auprc": float(test_results["auprc"]),
            "test_balanced_accuracy": float(test_results["balanced_accuracy"]),
        }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "val_auroc": float(best_val_auroc),
        "val_auprc": float(best_val_auprc),
        "val_balanced_accuracy": float(best_val_balanced_accuracy),
        "best_epoch": int(best_epoch),
    }
    metrics.update(test_metrics)
    return metrics


def _json_ready(value: Any) -> Any:
    """Convert nested values to JSON, mapping non-finite floats to null."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2) + "\n")


def _holdout_mismatches(
    saved: Dict[str, Any],
    seed: int,
    val_size: float,
    max_batch_size: int,
    objective: str,
    n_objective_seeds: int,
    required_keys: Sequence[str] = (
        "train_sample_ids",
        "val_sample_ids",
        "test_sample_ids",
    ),
    expected_fields: Optional[Dict[str, Any]] = None,
) -> List[str]:
    problems = []
    if int(saved.get("seed", -1)) != int(seed):
        problems.append(f"seed saved={saved.get('seed')} requested={seed}")
    saved_val = saved.get("val_size")
    if saved_val is None or not np.isclose(float(saved_val), float(val_size), rtol=0.0, atol=1e-8):
        problems.append(f"val_size saved={saved_val} requested={val_size}")
    if int(saved.get("max_batch_size", -1)) != int(max_batch_size):
        problems.append(
            f"max_batch_size saved={saved.get('max_batch_size')} requested={max_batch_size}"
        )
    if saved.get("objective") != objective:
        problems.append(f"objective saved={saved.get('objective')} requested={objective}")
    saved_seeds = saved.get("n_objective_seeds")
    if saved_seeds is None or int(saved_seeds) != int(n_objective_seeds):
        problems.append(
            f"n_objective_seeds saved={saved_seeds} requested={n_objective_seeds}"
        )
    for key in required_keys:
        if not saved.get(key):
            problems.append(f"missing {key}")
    for key, expected in (expected_fields or {}).items():
        if saved.get(key) != expected:
            problems.append(f"{key} saved={saved.get(key)} requested={expected}")
    return problems


def resolve_holdout_split(
    output_dir: Path,
    study_path: Path,
    *,
    seed: int,
    val_size: float,
    max_batch_size: int,
    objective: str,
    n_objective_seeds: int,
    build_split,
    required_keys: Sequence[str] = (
        "train_sample_ids",
        "val_sample_ids",
        "test_sample_ids",
    ),
    expected_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Reuse ``holdout_split.json`` when a study exists, or write a new one.

    A different seed, validation fraction, batch-size cap, objective, or
    seed count mixes Optuna trials that were scored on a different search.
    That case raises before ``create_study(..., load_if_exists=True)``
    reloads them. A study saved before the two-seed objective has no
    ``objective`` field and is rejected.
    """
    holdout_path = Path(output_dir) / "holdout_split.json"
    study_file = Path(study_path)
    study_exists = study_file.is_file() and study_file.stat().st_size > 0
    if study_exists:
        if not holdout_path.is_file():
            raise ValueError(
                f"Study database {study_file} already exists but {holdout_path.name} "
                "is missing. Refusing to resume because new trials would be mixed "
                "with scores from an unknown split."
            )
        saved = json.loads(holdout_path.read_text())
        problems = _holdout_mismatches(
            saved,
            seed,
            val_size,
            max_batch_size,
            objective,
            n_objective_seeds,
            required_keys=required_keys,
            expected_fields=expected_fields,
        )
        if problems:
            raise ValueError(
                "Refusing to resume the Optuna study because the holdout or "
                "search grid does not match the saved run: " + "; ".join(problems)
            )
        return saved

    payload = dict(build_split())
    payload["seed"] = int(seed)
    payload["val_size"] = float(val_size)
    payload["max_batch_size"] = int(max_batch_size)
    payload["objective"] = str(objective)
    payload["n_objective_seeds"] = int(n_objective_seeds)
    if expected_fields:
        payload.update(expected_fields)
    _write_json(holdout_path, payload)
    return payload


def _base_config(
    dataset: str,
    seed: int,
    epochs: int,
    patience: int,
    accumulation_steps: int,
    amp: str,
    output_dir: Path,
    cls_dirname: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a classification config and freeze GNN widths."""
    config = build_config(
        str(_PACKAGE_ROOT),
        dataset,
        seed=seed,
        epochs=epochs,
        batch_size=DEFAULT_MAX_BATCH_SIZE,
        lr=1e-4,
        n_folds=2,
        patience=patience,
        output_suffix="hpo",
        task="classification",
        accumulation_steps=accumulation_steps,
        amp=amp,
        cls_dirname=cls_dirname,
    )
    config["output_dir"] = str(output_dir)
    for key, value in FROZEN_GNN_WIDTHS.items():
        actual = config["model_params"].get(key)
        if actual != value:
            raise RuntimeError(
                f"Frozen width {key} is {value}, but build_config produced {actual}."
            )
    return config


def run_search(
    dataset: str,
    output_dir: Path,
    *,
    study_db: Optional[str] = None,
    best_params: Optional[str] = None,
    n_trials: int = DEFAULT_N_TRIALS,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_TRIAL_PATIENCE,
    retrain_epochs: int = DEFAULT_RETRAIN_EPOCHS,
    retrain_patience: int = DEFAULT_RETRAIN_PATIENCE,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    val_size: float = DEFAULT_VAL_SIZE,
    seed: int = 42,
    accumulation_steps: int = 4,
    amp: str = "off",
    num_workers: int = 0,
    device: Optional[str] = None,
    skip_retrain: bool = False,
    verbosity: int = 1,
    cls_dirname: Optional[str] = None,
) -> Dict[str, Any]:
    """Run TPE search on the lower of two validation AUROCs and retrain both seeds.

    Parameters
    ----------
    dataset : str
        TCGA cohort with a prepared ``<dataset>_cls`` directory.
    output_dir : pathlib.Path
        Run directory for the holdout file, the retrain weights, and the
        default sqlite and JSON paths.
    study_db, best_params : str, optional
        CLI overrides for the sqlite study and the JSON summary.
    n_trials : int, default=12
        Number of Optuna settings. Each setting is trained from two seeds.
    max_epochs : int, default=15
        Epoch budget of each short trial.
    patience : int, default=5
        Early-stopping patience during trials, on validation AUROC.
    retrain_epochs : int, default=200
        Epoch budget of the full retrain.
    retrain_patience : int, default=20
        Early-stopping patience of the retrain.
    max_batch_size : int, default=16
        Largest batch size the search may try.
    val_size : float, default=0.2
        Donor fraction in the validation holdout.
    seed : int, default=42
        Split seed and TPE seed.
    accumulation_steps : int, default=4
        Gradient accumulation, same default as the trainers.
    amp : str, default="off"
        Mixed precision: ``off``, ``bf16``, or ``fp16``.
    num_workers : int, default=0
        DataLoader workers.
    device : str, optional
        Torch device string. Default is CUDA when available, else CPU.
    skip_retrain : bool, default=False
        When True, write ``best_params.json`` without the long retrain.
    verbosity : int, default=1
        Logging level.
    cls_dirname : str, optional
        Directory under ``data/processed``. ``None`` reads ``<DATASET>_cls``.
        Use ``PRAD_gtex_cls`` for the Toil GTEx graphs.

    Returns
    -------
    dict
        Payload written to ``best_params.json``. ``objective`` is
        ``min_val_auroc``.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if max_epochs < 1 or retrain_epochs < 1:
        raise ValueError("max_epochs and retrain_epochs must be >= 1")
    if patience < 1 or retrain_patience < 1:
        raise ValueError("patience must be >= 1")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    study_path, params_path = resolve_artifact_paths(output_dir, study_db, best_params)
    if device:
        torch_device = torch.device(device)
    else:
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    config = _base_config(
        dataset=dataset,
        seed=seed,
        epochs=max_epochs,
        patience=patience,
        accumulation_steps=accumulation_steps,
        amp=amp,
        output_dir=output_dir,
        cls_dirname=cls_dirname,
    )
    labels_df = load_classification_samples(config)
    classes = set(float(value) for value in labels_df["label"].tolist())
    if classes != {0.0, 1.0}:
        raise ValueError(
            "Classification search needs both label 0 and label 1. "
            f"Found {sorted(classes)}."
        )

    id_to_donor = {
        str(sample_id): str(donor)
        for sample_id, donor in zip(labels_df["sample_id"], labels_df["patient_id"])
    }

    def _build_split() -> Dict[str, List[str]]:
        train_ids, val_ids, test_ids = grouped_train_val_test_split(
            labels_df["sample_id"].tolist(),
            labels_df["patient_id"].tolist(),
            labels_df["label"].tolist(),
            val_size=val_size,
            test_size=val_size,
            random_state=seed,
        )
        return {
            "train_sample_ids": [str(sample_id) for sample_id in train_ids.tolist()],
            "val_sample_ids": [str(sample_id) for sample_id in val_ids.tolist()],
            "test_sample_ids": [str(sample_id) for sample_id in test_ids.tolist()],
        }

    holdout_payload = resolve_holdout_split(
        output_dir,
        study_path,
        seed=seed,
        val_size=val_size,
        max_batch_size=max_batch_size,
        objective=OBJECTIVE_NAME,
        n_objective_seeds=N_OBJECTIVE_SEEDS,
        build_split=_build_split,
    )
    train_list = [str(sample_id) for sample_id in holdout_payload["train_sample_ids"]]
    val_list = [str(sample_id) for sample_id in holdout_payload["val_sample_ids"]]
    test_list = [str(sample_id) for sample_id in holdout_payload["test_sample_ids"]]
    train_donors = {id_to_donor[sample_id] for sample_id in train_list}
    val_donors = {id_to_donor[sample_id] for sample_id in val_list}
    test_donors = {id_to_donor[sample_id] for sample_id in test_list}
    if train_donors & val_donors or train_donors & test_donors or val_donors & test_donors:
        raise RuntimeError("Holdout leaked a donor across train, validation, and test")

    indexed = labels_df.set_index("sample_id")
    train_labels = indexed.reindex(train_list)["label"].to_numpy(dtype=float)

    log(verbosity, f"Dataset: {dataset} task=classification objective={OBJECTIVE_NAME}", min_level=0)
    log(verbosity, f"Device: {torch_device}", min_level=0)
    log(
        verbosity,
        f"Holdout: train={len(train_list)} donors={len(train_donors)} | "
        f"val={len(val_list)} donors={len(val_donors)} | "
        f"test={len(test_list)} donors={len(test_donors)} (not used for selection)",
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
    log(verbosity, "Frozen widths: " + ", ".join(
        f"{key}={value}" for key, value in FROZEN_GNN_WIDTHS.items()
    ), min_level=0)

    optuna = _load_optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = create_study(
        study_path,
        seed=seed,
        study_name=f"{dataset.lower()}_classification",
        n_warmup_steps=min(DEFAULT_PRUNER_WARMUP_STEPS, max_epochs),
    )

    def objective(trial):
        suggested = suggest_trial_params(trial, max_batch_size=max_batch_size)
        pos_weight = resolve_pos_weight(
            suggested["pos_weight_mode"],
            suggested["pos_weight_scale"],
            train_labels,
        )
        resolved = {
            "lr": float(suggested["lr"]),
            "weight_decay": float(suggested["weight_decay"]),
            "dropout": float(suggested["dropout"]),
            "batch_size": int(suggested["batch_size"]),
            "pos_weight": float(pos_weight),
            "pos_weight_mode": suggested["pos_weight_mode"],
            "pos_weight_scale": float(suggested["pos_weight_scale"]),
        }
        trial.set_user_attr("resolved", resolved)
        trial_config = apply_trial_params(config, resolved, pos_weight)
        trial_config["epochs"] = int(max_epochs)
        trial_config["early_stopping"] = {"patience": int(patience), "min_delta": 0.001}
        seeds = objective_seeds(seed, int(trial.number))
        log(
            verbosity,
            f"Trial {trial.number}: lr={resolved['lr']:.3e} "
            f"wd={resolved['weight_decay']:.3e} dropout={resolved['dropout']:.3f} "
            f"batch={resolved['batch_size']} pos_weight={resolved['pos_weight']:.4f} "
            f"({resolved['pos_weight_mode']}) seeds={seeds[0]},{seeds[1]}",
            min_level=0,
        )
        # Both seeds run to completion. Passing the Optuna trial in would
        # report the same epoch steps twice and let the pruner stop after
        # the first, luckier start.
        seed_runs: List[Dict[str, Any]] = []
        for seed_value in seeds:
            set_seed(seed_value)
            log(verbosity, f"Trial {trial.number} seed {seed_value}", min_level=0)
            metrics = train_classification_holdout(
                trial_config,
                train_list,
                val_list,
                labels_df,
                torch_device,
                trial=None,
                verbosity=verbosity,
                num_workers=num_workers,
                run_dir=None,
            )
            seed_runs.append(
                {
                    "seed": int(seed_value),
                    "val_auroc": float(metrics["val_auroc"]),
                    "val_auprc": metrics["val_auprc"],
                    "val_balanced_accuracy": metrics["val_balanced_accuracy"],
                    "best_epoch": metrics["best_epoch"],
                }
            )
            log(
                verbosity,
                f"Trial {trial.number} seed {seed_value} "
                f"val_auroc={float(metrics['val_auroc']):.4f}",
                min_level=0,
            )
        trial.set_user_attr("seed_runs", seed_runs)
        worse = worse_seed_record(seed_runs)
        trial.set_user_attr("val_auprc", worse["val_auprc"])
        trial.set_user_attr("val_balanced_accuracy", worse["val_balanced_accuracy"])
        trial.set_user_attr("best_epoch", worse["best_epoch"])
        auroc = float(worse["val_auroc"])
        if not np.isfinite(auroc):
            trial.set_user_attr("val_auroc_non_finite", True)
            return 0.0
        return auroc

    def _log_finished(study, trial):
        if trial.value is None:
            log(verbosity, f"Trial {trial.number} finished with state {trial.state.name}", min_level=0)
            return
        auprc = trial.user_attrs.get("val_auprc")
        auprc_text = f"{float(auprc):.4f}" if isinstance(auprc, (int, float)) and np.isfinite(auprc) else "nan"
        log(
            verbosity,
            f"Trial {trial.number} {OBJECTIVE_NAME}={float(trial.value):.4f} val AUPRC={auprc_text}",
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
        "dataset": dataset,
        "task": "classification",
        "objective": OBJECTIVE_NAME,
        "direction": "maximize",
        "best_value": float(best.value),
        "best_trial": int(best.number),
        "params": dict(best.params),
        "resolved": resolved,
        "frozen_widths": dict(FROZEN_GNN_WIDTHS),
        "val_auprc": best.user_attrs.get("val_auprc"),
        "val_balanced_accuracy": best.user_attrs.get("val_balanced_accuracy"),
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
            "n_train_donors": len(train_donors),
            "n_val_donors": len(val_donors),
            "n_test_donors": len(test_donors),
            "val_size": float(val_size),
        },
        "retrain": None,
    }
    _write_json(params_path, payload)
    log(
        verbosity,
        f"Best trial {best.number}: {OBJECTIVE_NAME}={float(best.value):.4f} "
        f"val AUPRC={payload['val_auprc']}",
        min_level=0,
    )
    log(verbosity, f"Wrote {params_path}", min_level=0)

    if skip_retrain:
        return payload

    if "lr" not in resolved:
        raise RuntimeError("Best trial is missing resolved hyperparameters")
    retrain_config = apply_trial_params(config, resolved, float(resolved["pos_weight"]))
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
        retrain_metrics = train_classification_holdout(
            retrain_config,
            train_list,
            val_list,
            labels_df,
            torch_device,
            trial=None,
            verbosity=verbosity,
            num_workers=num_workers,
            run_dir=retrain_dir,
            test_ids=test_list,
        )
        retrain_runs.append(
            {
                "seed": int(seed_value),
                "val_auroc": retrain_metrics["val_auroc"],
                "val_auprc": retrain_metrics["val_auprc"],
                "val_balanced_accuracy": retrain_metrics["val_balanced_accuracy"],
                "test_auroc": retrain_metrics["test_auroc"],
                "test_auprc": retrain_metrics["test_auprc"],
                "test_balanced_accuracy": retrain_metrics["test_balanced_accuracy"],
                "best_epoch": retrain_metrics["best_epoch"],
                "checkpoint": str(retrain_dir / "best_model.pt"),
            }
        )
        log(
            verbosity,
            f"Retrain seed {seed_value} val AUROC={retrain_metrics['val_auroc']:.4f} "
            f"test AUROC={retrain_metrics['test_auroc']:.4f}",
            min_level=0,
        )
    worse_retrain = worse_seed_record(retrain_runs)
    min_test_auroc = lower_finite(retrain_runs, "test_auroc")
    payload["retrain"] = {
        "seeds": retrain_runs,
        "min_val_auroc": worse_retrain["val_auroc"],
        "min_test_auroc": min_test_auroc,
        "worst_val_seed_test_auroc": worse_retrain["test_auroc"],
        "epochs": int(retrain_epochs),
        "patience": int(retrain_patience),
        "selection_holdout_note": (
            "val_auroc is optimistic validation on the same donor holdout used "
            "to choose hyperparameters. It is not an unbiased test metric. "
            "min_val_auroc is the lower of the two seeds."
        ),
        "test_note": (
            "test_auroc is a donor-grouped split excluded from hyperparameter "
            "selection. Early stopping still used the selection holdout. "
            "min_test_auroc is the lower finite test AUROC across seeds. "
            "worst_val_seed_test_auroc is the test score of the seed with the "
            "lower validation AUROC."
        ),
    }
    _write_json(params_path, payload)
    log(
        verbosity,
        f"Retrain {OBJECTIVE_NAME}={float(worse_retrain['val_auroc']):.4f} "
        f"min test AUROC={float(min_test_auroc):.4f}",
        min_level=0,
    )
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the classification or Cox hyperparameter-search CLI.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name. ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Optuna TPE search. The default task is classification, scored by "
            "the lower validation AUROC of two seeds. --task survival scores "
            "the lower validation C-index of two seeds. Weight decay stays at "
            "or below the learning rate. GNN widths stay frozen."
        )
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="BRCA",
        choices=list(_DATASETS),
        help="TCGA cohort with a prepared classification or survival directory",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="classification",
        choices=["classification", "survival"],
        help=(
            "classification (default) searches the tumor-versus-normal head. "
            "survival searches the Cox head."
        ),
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default="OS",
        help=(
            "Survival endpoint for --task survival (default OS). "
            f"Supported values: {', '.join(supported_survival_endpoints())}. "
            "Rejected when --task classification and the value is not OS."
        ),
    )
    parser.add_argument(
        "--cls-dirname",
        type=str,
        default=None,
        help=(
            "Classification input directory under data/processed. "
            "Default: <DATASET>_cls. Use PRAD_gtex_cls for the Toil GTEx run."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Run directory for study.db, best_params.json, and the retrain. "
            "Default: <moghet>/results/<dataset>_cls_hpo, or "
            "<moghet>/results/<cls-dirname>_hpo when --cls-dirname is set. "
            "A survival search defaults to <dataset>_<endpoint>_hpo."
        ),
    )
    parser.add_argument(
        "--study-db",
        type=str,
        default=None,
        help="Optuna sqlite path. Default: <output-dir>/study.db",
    )
    parser.add_argument(
        "--best-params",
        type=str,
        default=None,
        help="JSON summary path. Default: <output-dir>/best_params.json",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=DEFAULT_N_TRIALS,
        help=(
            "Optuna settings (default 12). Each setting is trained from two "
            "seeds. Classification uses the lower validation AUROC. "
            "Survival uses the lower validation C-index."
        ),
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=DEFAULT_MAX_EPOCHS,
        help=(
            "Epochs per short trial (default 15), with early stopping on "
            "validation AUROC for classification or validation C-index for survival"
        ),
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_TRIAL_PATIENCE,
        help="Early-stopping patience during trials (default 5)",
    )
    parser.add_argument(
        "--retrain-epochs",
        type=int,
        default=DEFAULT_RETRAIN_EPOCHS,
        help="Epochs for the full retrain with the best params (default 200)",
    )
    parser.add_argument(
        "--retrain-patience",
        type=int,
        default=DEFAULT_RETRAIN_PATIENCE,
        help="Early-stopping patience for the retrain (default 20)",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=None,
        help=(
            "Largest batch size to search. Choices are powers of two up to "
            "this cap. Default 16 for classification and 32 for survival."
        ),
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=DEFAULT_VAL_SIZE,
        help="Fraction of donors in the validation holdout (default 0.2)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split seed and TPE seed")
    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps (default 4)",
    )
    parser.add_argument(
        "--amp",
        type=str,
        default="off",
        choices=["off", "bf16", "fp16"],
        help="Mixed precision: off (default), bf16, or fp16",
    )
    parser.add_argument(
        "--dataloader-workers",
        type=int,
        default=0,
        help="DataLoader num_workers (default 0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device string (default: cuda if available else cpu)",
    )
    parser.add_argument(
        "--skip-retrain",
        action="store_true",
        help="Write best_params.json without the full retrain",
    )
    parser.add_argument(
        "--verbosity",
        type=str,
        default="normal",
        help="quiet|normal|verbose|debug (or 0|1|2|3)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point. Classification stays the default search."""
    args = parse_args(argv)
    verbosity = parse_verbosity(args.verbosity)
    task = str(args.task).strip().lower()
    if task == "classification" and str(args.endpoint).strip().upper() != "OS":
        raise ValueError(
            "--endpoint is a survival option. Pass --task survival to search "
            f"the Cox head, or leave --endpoint at OS. Got {args.endpoint!r}."
        )
    if task == "survival" and args.cls_dirname is not None:
        raise ValueError(
            "--cls-dirname selects a classification directory and cannot be "
            "used with --task survival."
        )
    max_batch_size = args.max_batch_size
    if max_batch_size is None:
        max_batch_size = 32 if task == "survival" else DEFAULT_MAX_BATCH_SIZE
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else default_output_dir(
            args.dataset,
            cls_dirname=args.cls_dirname,
            task=task,
            endpoint=args.endpoint,
        )
    )
    if task == "survival":
        from training.survival_hparam_search import run_survival_search

        run_survival_search(
            args.dataset,
            output_dir,
            endpoint=args.endpoint,
            study_db=args.study_db,
            best_params=args.best_params,
            n_trials=args.n_trials,
            max_epochs=args.max_epochs,
            patience=args.patience,
            retrain_epochs=args.retrain_epochs,
            retrain_patience=args.retrain_patience,
            max_batch_size=max_batch_size,
            val_size=args.val_size,
            seed=args.seed,
            accumulation_steps=args.accumulation_steps,
            amp=args.amp,
            num_workers=args.dataloader_workers,
            device=args.device,
            skip_retrain=args.skip_retrain,
            verbosity=verbosity,
        )
        return
    run_search(
        args.dataset,
        output_dir,
        study_db=args.study_db,
        best_params=args.best_params,
        n_trials=args.n_trials,
        max_epochs=args.max_epochs,
        patience=args.patience,
        retrain_epochs=args.retrain_epochs,
        retrain_patience=args.retrain_patience,
        max_batch_size=max_batch_size,
        val_size=args.val_size,
        seed=args.seed,
        accumulation_steps=args.accumulation_steps,
        amp=args.amp,
        num_workers=args.dataloader_workers,
        device=args.device,
        skip_retrain=args.skip_retrain,
        verbosity=verbosity,
        cls_dirname=args.cls_dirname,
    )


if __name__ == "__main__":
    main()
