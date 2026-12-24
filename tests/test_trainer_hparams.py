"""CPU tests for trainer weight-decay and dropout flags."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from training.fold_train import (  # noqa: E402
    assert_resume_training_hparams,
    build_config,
    save_fold_splits,
    train_one_fold,
)
from training.train import parse_args as parse_train_args  # noqa: E402
from training.train_multi_gpu import parse_args as parse_multi_args  # noqa: E402


def _stub_processed_prad(tmp_path: Path) -> Path:
    processed = tmp_path / "data" / "processed" / "PRAD"
    processed.mkdir(parents=True)
    (processed / "id_mappings.json").write_text(
        '{"pathway_id_to_idx": {"p1": 0, "p2": 1}}'
    )
    return tmp_path


def _pathway_graph(n_genes: int, pathway_idx: int) -> HeteroData:
    graph = HeteroData()
    graph["gene"].x = torch.randn(n_genes, 3)
    src = torch.arange(0, n_genes - 1)
    dst = src + 1
    graph["gene", "to", "gene"].edge_index = torch.stack([src, dst], dim=0)
    graph.pathway_idx = torch.tensor(pathway_idx)
    return graph


def test_build_config_defaults_keep_previous_weight_decay_and_dropout(tmp_path):
    root = _stub_processed_prad(tmp_path)
    cfg = build_config(str(root), "PRAD", output_suffix="unit")
    assert cfg["weight_decay"] == pytest.approx(0.0)
    assert cfg["model_params"]["dropout_rate"] == pytest.approx(0.3)


def test_build_config_accepts_weight_decay_equal_to_lr(tmp_path):
    root = _stub_processed_prad(tmp_path)
    cfg = build_config(
        str(root),
        "PRAD",
        output_suffix="unit",
        lr=1e-4,
        weight_decay=1e-4,
    )
    assert cfg["weight_decay"] == pytest.approx(1e-4)
    assert cfg["lr"] == pytest.approx(1e-4)


def test_build_config_stores_requested_weight_decay_and_dropout(tmp_path):
    root = _stub_processed_prad(tmp_path)
    cfg = build_config(
        str(root),
        "PRAD",
        output_suffix="unit",
        lr=2e-4,
        weight_decay=1.5e-6,
        dropout=0.31,
    )
    assert cfg["lr"] == pytest.approx(2e-4)
    assert cfg["weight_decay"] == pytest.approx(1.5e-6)
    assert cfg["model_params"]["dropout_rate"] == pytest.approx(0.31)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"weight_decay": -1e-6}, "weight_decay"),
        ({"weight_decay": float("nan")}, "weight_decay"),
        ({"weight_decay": 2e-4, "lr": 1e-4}, "weight_decay"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": float("nan")}, "dropout"),
        ({"lr": 0.0}, "lr"),
        ({"lr": float("inf")}, "lr"),
    ],
)
def test_build_config_rejects_invalid_weight_decay_or_dropout(tmp_path, kwargs, match):
    root = _stub_processed_prad(tmp_path)
    with pytest.raises(ValueError, match=match):
        build_config(str(root), "PRAD", output_suffix="unit", **kwargs)


def test_train_clis_accept_weight_decay_and_dropout(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--dataset",
            "PRAD",
            "--weight-decay",
            "1.43e-6",
            "--dropout",
            "0.311",
        ],
    )
    args = parse_train_args()
    assert args.weight_decay == pytest.approx(1.43e-6)
    assert args.dropout == pytest.approx(0.311)

    monkeypatch.setattr(
        sys,
        "argv",
        ["train_multi_gpu", "--dataset", "PRAD"],
    )
    defaults = parse_multi_args()
    assert defaults.weight_decay == pytest.approx(0.0)
    assert defaults.dropout == pytest.approx(0.3)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_multi_gpu",
            "--dataset",
            "PRAD",
            "--weight-decay",
            "1.43e-6",
            "--dropout",
            "0.311",
        ],
    )
    multi = parse_multi_args()
    assert multi.weight_decay == pytest.approx(1.43e-6)
    assert multi.dropout == pytest.approx(0.311)


def test_resume_rejects_changed_weight_decay(tmp_path):
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()
    (fold_dir / "split_info.json").write_text(
        json.dumps({"lr": 1e-4, "weight_decay": 0.0, "dropout": 0.3})
    )
    root = _stub_processed_prad(tmp_path)
    cfg = build_config(
        str(root),
        "PRAD",
        output_suffix="unit",
        weight_decay=1e-6,
        dropout=0.3,
    )
    with pytest.raises(ValueError, match="weight_decay"):
        assert_resume_training_hparams(str(fold_dir), cfg)


def _write_survival_cohort(root: Path) -> list[str]:
    processed = root / "data" / "processed" / "PRAD"
    graph_dir = processed / "hierarchical_patient_data"
    graph_dir.mkdir(parents=True, exist_ok=True)
    patient_ids = [f"TCGA-HC-{index:04d}" for index in range(12)]
    for patient_id in patient_ids:
        torch.save(
            {
                "patient_id": patient_id,
                "intra_pathway_graphs": [
                    _pathway_graph(3, 0),
                    _pathway_graph(4, 1),
                ],
                "clinical_features": torch.zeros(1, 1),
            },
            graph_dir / f"{patient_id}.pt",
        )
    survival = pd.DataFrame(
        {
            "OS": [1.0 if index % 3 == 0 else 0.0 for index in range(12)],
            "OS.time": [80.0 + 10.0 * index for index in range(12)],
        },
        index=patient_ids,
    )
    clinical = pd.DataFrame(
        {"age": [50.0 + index for index in range(12)]},
        index=patient_ids,
    )
    survival.to_csv(processed / "patient_survival.csv")
    clinical.to_csv(processed / "patient_clinical_features.csv")
    return patient_ids


def _survival_fold_config(root: Path, **overrides):
    kwargs = dict(
        output_suffix="unit_hparams",
        epochs=1,
        batch_size=4,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        n_folds=2,
        patience=2,
        accumulation_steps=1,
    )
    kwargs.update(overrides)
    return build_config(str(root), "PRAD", **kwargs)


def _train_survival_fold(cfg, patient_ids, *, resume=False):
    return train_one_fold(
        fold=0,
        train_patient_ids=patient_ids[:6],
        val_patient_ids=patient_ids[6:9],
        test_patient_ids=patient_ids[9:],
        config=cfg,
        device=torch.device("cpu"),
        resume=resume,
        verbosity=0,
    )


def test_survival_fold_trains_with_requested_weight_decay_and_dropout(tmp_path):
    root = _stub_processed_prad(tmp_path)
    patient_ids = _write_survival_cohort(root)
    cfg = _survival_fold_config(root)
    result = _train_survival_fold(cfg, patient_ids)
    fold_dir = Path(cfg["output_dir"]) / "fold_0"
    saved = json.loads((fold_dir / "split_info.json").read_text())
    params = json.loads((fold_dir / "model_params.json").read_text())
    checkpoint = torch.load(fold_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert saved["weight_decay"] == pytest.approx(1e-4)
    assert saved["dropout"] == pytest.approx(0.2)
    assert params["dropout_rate"] == pytest.approx(0.2)
    assert checkpoint["optimizer_state_dict"]["param_groups"][0]["weight_decay"] == pytest.approx(
        1e-4
    )
    assert np.isfinite(float(result["test_c_index"]))


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"lr": 2e-3}, "lr"),
        ({"weight_decay": 2e-4}, "weight_decay"),
        ({"dropout": 0.4}, "dropout"),
    ],
)
def test_completed_fold_resume_rejects_changed_hparams(tmp_path, overrides, match):
    root = _stub_processed_prad(tmp_path)
    patient_ids = _write_survival_cohort(root)
    cfg = _survival_fold_config(root)
    _train_survival_fold(cfg, patient_ids)
    changed = _survival_fold_config(root, **overrides)
    with pytest.raises(ValueError, match=match):
        _train_survival_fold(changed, patient_ids, resume=True)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"lr": 2e-3}, "lr"),
        ({"weight_decay": 2e-4}, "weight_decay"),
        ({"dropout": 0.4}, "dropout"),
    ],
)
def test_in_progress_fold_resume_rejects_changed_hparams(tmp_path, overrides, match):
    root = _stub_processed_prad(tmp_path)
    patient_ids = _write_survival_cohort(root)
    cfg = _survival_fold_config(root)
    _train_survival_fold(cfg, patient_ids)
    fold_dir = Path(cfg["output_dir"]) / "fold_0"
    (fold_dir / "fold_result.json").unlink()
    changed = _survival_fold_config(root, **overrides)
    with pytest.raises(ValueError, match=match):
        _train_survival_fold(changed, patient_ids, resume=True)


def test_fold_resume_succeeds_when_hparams_match(tmp_path):
    root = _stub_processed_prad(tmp_path)
    patient_ids = _write_survival_cohort(root)
    cfg = _survival_fold_config(root)
    first = _train_survival_fold(cfg, patient_ids)
    completed = _train_survival_fold(cfg, patient_ids, resume=True)
    assert completed["test_c_index"] == pytest.approx(first["test_c_index"])

    fold_dir = Path(cfg["output_dir"]) / "fold_0"
    (fold_dir / "fold_result.json").unlink()
    resumed = _train_survival_fold(cfg, patient_ids, resume=True)
    assert np.isfinite(float(resumed["test_c_index"]))


def test_legacy_missing_key_resume_is_rejected(tmp_path):
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()
    (fold_dir / "split_info.json").write_text(json.dumps({"fold": 0, "device": "cpu"}))
    (fold_dir / "fold_result.json").write_text(json.dumps({"test_c_index": 0.5}))
    root = _stub_processed_prad(tmp_path)
    cfg = build_config(str(root), "PRAD", output_suffix="unit")
    with pytest.raises(ValueError, match="missing"):
        assert_resume_training_hparams(str(fold_dir), cfg)


def test_legacy_resume_recovers_hparams_from_checkpoint_and_model_params(tmp_path):
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()
    (fold_dir / "split_info.json").write_text(json.dumps({"fold": 0}))
    (fold_dir / "model_params.json").write_text(json.dumps({"dropout_rate": 0.2}))
    torch.save(
        {
            "optimizer_state_dict": {
                "param_groups": [{"lr": 1e-3, "weight_decay": 1e-4}]
            }
        },
        fold_dir / "checkpoint.pt",
    )
    root = _stub_processed_prad(tmp_path)
    matching = build_config(
        str(root),
        "PRAD",
        output_suffix="unit",
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
    )
    assert_resume_training_hparams(str(fold_dir), matching)

    changed = build_config(
        str(root),
        "PRAD",
        output_suffix="unit",
        lr=2e-3,
        weight_decay=1e-4,
        dropout=0.2,
    )
    with pytest.raises(ValueError, match="lr"):
        assert_resume_training_hparams(str(fold_dir), changed)


def test_save_fold_splits_overwrite_false_preserves_existing_fields(tmp_path):
    output_dir = tmp_path / "run"
    fold_dir = output_dir / "fold_0"
    fold_dir.mkdir(parents=True)
    original = {
        "fold": 0,
        "device": "cpu",
        "task": "classification",
        "pos_weight": 1.5,
        "pos_weight_source": "train_fold_counts",
        "lr": 1e-4,
        "weight_decay": 0.0,
        "dropout": 0.3,
    }
    (fold_dir / "split_info.json").write_text(json.dumps(original))
    root = _stub_processed_prad(tmp_path)
    cfg = build_config(
        str(root),
        "PRAD",
        output_suffix="unit",
        lr=2e-4,
        weight_decay=1e-5,
        dropout=0.4,
    )
    save_fold_splits(
        str(output_dir),
        [{"fold": 0, "train_patient_ids": ["a"], "val_patient_ids": ["b"], "test_patient_ids": ["c"]}],
        config=cfg,
        overwrite=False,
    )
    saved = json.loads((fold_dir / "split_info.json").read_text())
    assert saved == original


def test_classification_fold_wires_weight_decay_and_dropout(tmp_path):
    processed = tmp_path / "data" / "processed" / "PRAD_cls"
    graph_dir = processed / "hierarchical_patient_data"
    graph_dir.mkdir(parents=True)
    (processed / "id_mappings.json").write_text(
        '{"pathway_id_to_idx": {"p1": 0, "p2": 1}}'
    )
    sample_ids = []
    rows = []
    for index in range(6):
        donor = f"TCGA-HC-{index:04d}"
        for sample_code, label, sample_type in (
            ("01", 1.0, "Primary Tumor"),
            ("11", 0.0, "Solid Tissue Normal"),
        ):
            sample_id = f"{donor}-{sample_code}"
            sample_ids.append(sample_id)
            rows.append(
                {
                    "sample_id": sample_id,
                    "patient_id": donor,
                    "label": label,
                    "sample_type": sample_type,
                }
            )
            torch.save(
                {
                    "patient_id": sample_id,
                    "intra_pathway_graphs": [
                        _pathway_graph(3, 0),
                        _pathway_graph(4, 1),
                    ],
                    "clinical_features": torch.zeros(1, 1),
                },
                graph_dir / f"{sample_id}.pt",
            )
    pd.DataFrame(rows).to_csv(processed / "sample_labels.csv", index=False)

    cfg = build_config(
        str(tmp_path),
        "PRAD",
        task="classification",
        output_suffix="unit_cls_hparams",
        epochs=1,
        batch_size=4,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        n_folds=2,
        patience=2,
        accumulation_steps=1,
    )
    result = train_one_fold(
        fold=0,
        train_patient_ids=sample_ids[:6],
        val_patient_ids=sample_ids[6:9],
        test_patient_ids=sample_ids[9:],
        config=cfg,
        device=torch.device("cpu"),
        verbosity=0,
    )
    fold_dir = Path(cfg["output_dir"]) / "fold_0"
    saved = json.loads((fold_dir / "split_info.json").read_text())
    params = json.loads((fold_dir / "model_params.json").read_text())
    checkpoint = torch.load(
        fold_dir / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert saved["weight_decay"] == pytest.approx(1e-4)
    assert saved["dropout"] == pytest.approx(0.2)
    assert saved["task"] == "classification"
    assert params["dropout_rate"] == pytest.approx(0.2)
    assert checkpoint["optimizer_state_dict"]["param_groups"][0]["weight_decay"] == pytest.approx(
        1e-4
    )
    assert "test_auroc" in result
