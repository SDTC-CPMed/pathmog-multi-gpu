"""CPU tests for the classification Optuna search helpers.

The survival trainers must stay importable without Optuna. The study test
skips when Optuna is not installed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from training.fold_train import build_config  # noqa: E402
from training.hparam_search import (  # noqa: E402
    DEFAULT_MAX_EPOCHS,
    DEFAULT_N_TRIALS,
    DEFAULT_RETRAIN_EPOCHS,
    DEFAULT_RETRAIN_PATIENCE,
    FROZEN_GNN_WIDTHS,
    OBJECTIVE_NAME,
    apply_trial_params,
    batch_size_choices,
    lower_finite,
    make_patient_grouped_holdout,
    objective_seeds,
    parse_args,
    resolve_artifact_paths,
    resolve_holdout_split,
    resolve_pos_weight,
    run_search,
    suggest_trial_params,
    worse_seed_record,
)


_SURVIVAL_MODULES = (
    "__init__.py",
    "train.py",
    "train_multi_gpu.py",
    "engine.py",
    "fold_train.py",
    "loss.py",
    "splits.py",
)


class _RecordingTrial:
    """Minimal stand-in for an Optuna trial."""

    def __init__(self, mode="scaled"):
        self.mode = mode
        self.names = []

    def suggest_float(self, name, low, high, log=False):
        self.names.append(name)
        return float(low)

    def suggest_categorical(self, name, choices):
        self.names.append(name)
        if name == "pos_weight_mode":
            return self.mode
        if name == "batch_size":
            return choices[-1]
        return choices[0]


class _RatioAtCeilingTrial(_RecordingTrial):
    """Return the high bound for the weight-decay ratio and the low bound otherwise."""

    def suggest_float(self, name, low, high, log=False):
        self.names.append(name)
        if name == "wd_over_lr":
            return float(high)
        return float(low)


def test_survival_modules_do_not_import_optuna():
    root = MOGHET / "training"
    for name in _SURVIVAL_MODULES:
        text = (root / name).read_text()
        assert "import optuna" not in text
        assert "hparam_search" not in text or name == "__init__.py"


def test_search_space_freezes_gnn_widths_and_targets_auroc():
    assert OBJECTIVE_NAME == "min_val_auroc"
    assert FROZEN_GNN_WIDTHS["gnn_hidden_channels"] == 64
    assert FROZEN_GNN_WIDTHS["pathway_out_channels"] == 128
    assert DEFAULT_N_TRIALS == 12
    assert DEFAULT_MAX_EPOCHS == 15
    assert DEFAULT_RETRAIN_EPOCHS == 200
    assert DEFAULT_RETRAIN_PATIENCE == 20

    trial = _RecordingTrial("scaled")
    params = suggest_trial_params(trial, max_batch_size=16)
    off_trial = _RecordingTrial("off")
    off_params = suggest_trial_params(off_trial, max_batch_size=16)
    assert "pos_weight_scale" not in off_trial.names
    assert off_params["pos_weight_scale"] == 1.0
    assert off_params["pos_weight_mode"] == "off"
    assert set(params) == {
        "lr",
        "wd_over_lr",
        "weight_decay",
        "dropout",
        "batch_size",
        "pos_weight_mode",
        "pos_weight_scale",
    }
    assert params["weight_decay"] <= params["lr"]
    for frozen in FROZEN_GNN_WIDTHS:
        assert frozen not in trial.names
    assert params["batch_size"] in batch_size_choices(16)
    assert params["batch_size"] <= 16
    assert batch_size_choices(16) == [4, 8, 16]
    assert 32 not in batch_size_choices(16)


def test_weight_decay_stays_at_or_below_the_learning_rate(tmp_path):
    params = suggest_trial_params(_RecordingTrial("balanced"), max_batch_size=8)
    assert params["wd_over_lr"] <= 1.0
    assert params["weight_decay"] == pytest.approx(params["lr"] * params["wd_over_lr"])
    ceiling = suggest_trial_params(_RatioAtCeilingTrial("off"), max_batch_size=8)
    assert ceiling["wd_over_lr"] == pytest.approx(1.0)
    assert ceiling["weight_decay"] == pytest.approx(ceiling["lr"])
    cfg = build_config(str(tmp_path), "BRCA", task="classification", num_pathways=3, output_suffix="hpo")
    too_large = dict(params)
    too_large["weight_decay"] = params["lr"] * 10
    with pytest.raises(ValueError, match="weight_decay must be <= lr"):
        apply_trial_params(cfg, too_large, pos_weight=1.0)


def test_objective_uses_the_lower_of_two_seeds():
    assert objective_seeds(42, 0) == (42, 43)
    assert objective_seeds(42, 18) == (78, 79)
    worse = worse_seed_record(
        [
            {"seed": 78, "val_auroc": 0.67},
            {"seed": 79, "val_auroc": 0.41},
        ]
    )
    assert worse["seed"] == 79
    failed = worse_seed_record(
        [
            {"seed": 1, "val_auroc": float("nan")},
            {"seed": 2, "val_auroc": 0.55},
        ]
    )
    assert failed["seed"] == 1
    tied_with_zero = worse_seed_record(
        [
            {"seed": 1, "val_auroc": 0.0},
            {"seed": 2, "val_auroc": float("nan")},
        ]
    )
    assert tied_with_zero["seed"] == 2
    assert lower_finite(
        [{"test_auroc": 0.85}, {"test_auroc": 0.72}, {"test_auroc": float("nan")}],
        "test_auroc",
    ) == pytest.approx(0.72)


def test_resolve_pos_weight_modes():
    labels = [1.0, 1.0, 0.0]
    assert resolve_pos_weight("off", 4.0, labels) == 1.0
    assert resolve_pos_weight("balanced", 4.0, labels) == pytest.approx(0.5)
    assert resolve_pos_weight("scaled", 4.0, labels) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="pos_weight mode"):
        resolve_pos_weight("accuracy", 1.0, labels)


def test_apply_trial_params_keeps_frozen_widths(tmp_path):
    cfg = build_config(
        str(tmp_path),
        "BRCA",
        task="classification",
        num_pathways=3,
        output_suffix="hpo",
    )
    params = suggest_trial_params(_RecordingTrial("balanced"), max_batch_size=8)
    updated = apply_trial_params(cfg, params, pos_weight=0.4)
    for key, value in FROZEN_GNN_WIDTHS.items():
        assert updated["model_params"][key] == value
    assert updated["model_params"]["dropout_rate"] == params["dropout"]
    assert updated["lr"] == params["lr"]
    assert updated["weight_decay"] == params["weight_decay"]
    assert updated["batch_size"] == params["batch_size"]
    assert updated["pos_weight"] == pytest.approx(0.4)
    assert updated["task"] == "classification"
    assert updated["loss"] == "bce_with_logits"
    assert cfg["model_params"]["dropout_rate"] == pytest.approx(0.3)

    leaked = dict(params)
    leaked["gnn_hidden_channels"] = 32
    with pytest.raises(ValueError, match="frozen width"):
        apply_trial_params(cfg, leaked, pos_weight=1.0)


def test_holdout_and_artifact_paths_come_from_arguments(tmp_path):
    sample_ids = []
    patient_ids = []
    for index in range(8):
        donor = f"TCGA-B2-{index:04d}"
        sample_ids.extend([f"{donor}-01", f"{donor}-11"])
        patient_ids.extend([donor, donor])
    labels = [1.0 if sample_id.endswith("-01") else 0.0 for sample_id in sample_ids]
    train_ids, val_ids = make_patient_grouped_holdout(
        sample_ids, patient_ids, labels, val_size=0.25, seed=1
    )
    label_of = dict(zip(sample_ids, labels))
    assert {int(label_of[str(sample_id)]) for sample_id in train_ids} == {0, 1}
    assert {int(label_of[str(sample_id)]) for sample_id in val_ids} == {0, 1}
    donor_of = dict(zip(sample_ids, patient_ids))
    train_donors = {donor_of[str(sample_id)] for sample_id in train_ids}
    val_donors = {donor_of[str(sample_id)] for sample_id in val_ids}
    assert train_donors.isdisjoint(val_donors)

    study_db, best_params = resolve_artifact_paths(
        tmp_path / "run",
        study_db=str(tmp_path / "custom" / "study.db"),
        best_params=str(tmp_path / "custom" / "best_params.json"),
    )
    assert study_db == (tmp_path / "custom" / "study.db").resolve()
    assert best_params == (tmp_path / "custom" / "best_params.json").resolve()

    args = parse_args(
        [
            "--dataset",
            "PRAD",
            "--output-dir",
            str(tmp_path / "prad_run"),
            "--n-trials",
            "3",
            "--max-epochs",
            "2",
            "--retrain-epochs",
            "4",
            "--max-batch-size",
            "8",
            "--skip-retrain",
        ]
    )
    assert args.dataset == "PRAD"
    assert args.n_trials == 3
    assert args.max_epochs == 2
    assert args.retrain_epochs == 4
    assert args.max_batch_size == 8
    assert args.skip_retrain is True


def test_create_study_uses_tpe_and_does_not_prune(tmp_path):
    optuna = pytest.importorskip("optuna")
    from training.hparam_search import create_study

    study = create_study(tmp_path / "study.db", seed=0, study_name="unit_cls")
    assert study.direction.name == "MAXIMIZE"
    assert type(study.sampler).__name__ == "TPESampler"
    assert type(study.pruner).__name__ == "NopPruner"

    def objective(trial):
        params = suggest_trial_params(trial, max_batch_size=8)
        assert "gnn_hidden_channels" not in params
        trial.set_user_attr("val_auprc", 0.3)
        trial.set_user_attr("val_balanced_accuracy", 0.1)
        return 0.2 + float(params["dropout"])

    study.optimize(objective, n_trials=2)
    assert study.best_value == max(trial.value for trial in study.trials)
    assert (tmp_path / "study.db").is_file()
    assert optuna is not None


def test_resume_reuses_holdout_and_rejects_a_different_grid(tmp_path):
    saved = {
        "train_sample_ids": ["TCGA-AA-0001-01", "TCGA-AA-0001-11"],
        "val_sample_ids": ["TCGA-AA-0002-01", "TCGA-AA-0002-11"],
        "test_sample_ids": ["TCGA-AA-0003-01", "TCGA-AA-0003-11"],
        "seed": 3,
        "val_size": 0.2,
        "max_batch_size": 8,
        "objective": "min_val_auroc",
        "n_objective_seeds": 2,
    }
    (tmp_path / "holdout_split.json").write_text(json.dumps(saved))
    (tmp_path / "study.db").write_bytes(b"existing-study")

    def _unexpected():
        raise AssertionError("resuming a matching study must reuse the saved split")

    loaded = resolve_holdout_split(
        tmp_path,
        tmp_path / "study.db",
        seed=3,
        val_size=0.2,
        max_batch_size=8,
        objective="min_val_auroc",
        n_objective_seeds=2,
        build_split=_unexpected,
    )
    assert loaded["test_sample_ids"] == saved["test_sample_ids"]
    with pytest.raises(ValueError, match="seed"):
        resolve_holdout_split(
            tmp_path,
            tmp_path / "study.db",
            seed=4,
            val_size=0.2,
            max_batch_size=8,
            objective="min_val_auroc",
            n_objective_seeds=2,
            build_split=_unexpected,
        )
    with pytest.raises(ValueError, match="max_batch_size"):
        resolve_holdout_split(
            tmp_path,
            tmp_path / "study.db",
            seed=3,
            val_size=0.2,
            max_batch_size=16,
            objective="min_val_auroc",
            n_objective_seeds=2,
            build_split=_unexpected,
        )
    old_study = tmp_path / "old"
    old_study.mkdir()
    old_saved = dict(saved)
    old_saved.pop("objective")
    old_saved.pop("n_objective_seeds")
    (old_study / "holdout_split.json").write_text(json.dumps(old_saved))
    (old_study / "study.db").write_bytes(b"existing-study")
    with pytest.raises(ValueError, match="objective"):
        resolve_holdout_split(
            old_study,
            old_study / "study.db",
            seed=3,
            val_size=0.2,
            max_batch_size=8,
            objective="min_val_auroc",
            n_objective_seeds=2,
            build_split=_unexpected,
        )

    fresh = tmp_path / "fresh"
    written = resolve_holdout_split(
        fresh,
        fresh / "study.db",
        seed=1,
        val_size=0.25,
        max_batch_size=4,
        objective="min_val_auroc",
        n_objective_seeds=2,
        build_split=lambda: {
            "train_sample_ids": ["a-01"],
            "val_sample_ids": ["b-11"],
            "test_sample_ids": ["c-01"],
        },
    )
    assert written["seed"] == 1
    assert written["max_batch_size"] == 4
    assert written["objective"] == "min_val_auroc"
    assert written["n_objective_seeds"] == 2
    assert (fresh / "holdout_split.json").is_file()


def test_run_search_reports_both_seeds_and_the_lower_test_score(tmp_path, monkeypatch):
    labels = pd.DataFrame(
        [
            {
                "sample_id": f"TCGA-AA-{index:04d}-01",
                "patient_id": f"TCGA-AA-{index:04d}",
                "label": float(index % 2),
                "sample_type": "Primary Tumor" if index % 2 else "Normal Tissue",
            }
            for index in range(20)
        ]
    )
    calls = {"n": 0}

    def fake_train(
        config,
        train_list,
        val_list,
        labels_df,
        device,
        trial=None,
        verbosity=1,
        num_workers=0,
        run_dir=None,
        test_ids=None,
    ):
        calls["n"] += 1
        if test_ids is None:
            auroc = 0.91 if calls["n"] == 1 else 0.42
            return {
                "val_auroc": auroc,
                "val_auprc": 0.5,
                "val_balanced_accuracy": 0.5,
                "best_epoch": 1,
            }
        val_auroc, test_auroc = (0.90, 0.50) if calls["n"] == 3 else (0.40, 0.80)
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "best_model.pt").write_bytes(b"weights")
        return {
            "val_auroc": val_auroc,
            "val_auprc": 0.5,
            "val_balanced_accuracy": 0.5,
            "test_auroc": test_auroc,
            "test_auprc": 0.5,
            "test_balanced_accuracy": 0.5,
            "best_epoch": 2,
        }

    def build_without_cohort_files(*args, **kwargs):
        kwargs.setdefault("num_pathways", 3)
        return build_config(*args, **kwargs)

    monkeypatch.setattr(
        "training.hparam_search.build_config",
        build_without_cohort_files,
    )
    monkeypatch.setattr(
        "training.hparam_search.load_classification_samples",
        lambda config: labels,
    )
    monkeypatch.setattr(
        "training.hparam_search.train_classification_holdout",
        fake_train,
    )
    payload = run_search(
        "PRAD",
        tmp_path / "search",
        n_trials=1,
        max_epochs=1,
        patience=1,
        retrain_epochs=1,
        retrain_patience=1,
        max_batch_size=4,
        seed=42,
        verbosity=0,
        device="cpu",
    )
    assert calls["n"] == 4
    assert payload["best_value"] == pytest.approx(0.42)
    assert [row["seed"] for row in payload["seed_runs"]] == [42, 43]
    assert payload["objective_seeds"] == [42, 43]
    retrain = payload["retrain"]
    assert [row["seed"] for row in retrain["seeds"]] == [42, 43]
    assert retrain["min_val_auroc"] == pytest.approx(0.40)
    assert retrain["min_test_auroc"] == pytest.approx(0.50)
    assert retrain["worst_val_seed_test_auroc"] == pytest.approx(0.80)
    for seed_value in (42, 43):
        checkpoint = tmp_path / "search" / "retrain" / f"seed_{seed_value}" / "best_model.pt"
        assert checkpoint.is_file()
    holdout = json.loads((tmp_path / "search" / "holdout_split.json").read_text())
    assert holdout["objective"] == "min_val_auroc"
    assert holdout["n_objective_seeds"] == 2
