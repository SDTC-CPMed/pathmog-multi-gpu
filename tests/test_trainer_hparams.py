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


def test_survival_fold_trains_with_requested_weight_decay_and_dropout(tmp_path):
    root = _stub_processed_prad(tmp_path)
    processed = root / "data" / "processed" / "PRAD"
    graph_dir = processed / "hierarchical_patient_data"
    graph_dir.mkdir()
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

    cfg = build_config(
        str(root),
        "PRAD",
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
    result = train_one_fold(
        fold=0,
        train_patient_ids=patient_ids[:6],
        val_patient_ids=patient_ids[6:9],
        test_patient_ids=patient_ids[9:],
        config=cfg,
        device=torch.device("cpu"),
        verbosity=0,
    )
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
