"""CPU tests for survival endpoint options. No full graph cohort is required."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from core.data_loader import ClassificationDataset, HierarchicalDataset  # noqa: E402
from core.survival_endpoint import resolve_survival_endpoint  # noqa: E402
from data_processing.attach_survival_endpoints import attach_survival_endpoints  # noqa: E402
from data_processing.data_preparation import DataPreparation  # noqa: E402
from training.fold_train import build_config, load_classification_samples  # noqa: E402


def _write_graph(directory: Path, sample_id: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "patient_id": sample_id,
            "clinical_features": torch.ones(1, 2),
            "intra_pathway_graphs": [],
            "time": torch.tensor(99.0),
            "event": torch.tensor(1.0),
        },
        directory / f"{sample_id}.pt",
    )


def test_default_endpoint_is_os(tmp_path, monkeypatch):
    cfg = build_config(str(tmp_path), "PRAD", num_pathways=2, output_suffix="unit")
    assert cfg["task"] == "survival"
    assert cfg["loss"] == "cox"
    assert cfg["endpoint"] == "OS"
    assert cfg["output_dir"].endswith("prad_unit")
    assert not cfg["output_dir"].endswith("prad_unit_os")

    from training.train import parse_args as parse_train
    from training.train_multi_gpu import parse_args as parse_multi

    monkeypatch.setattr(sys, "argv", ["train"])
    train_args = parse_train()
    assert train_args.task == "survival"
    assert train_args.endpoint == "OS"

    monkeypatch.setattr(sys, "argv", ["train_multi_gpu"])
    multi_args = parse_multi()
    assert multi_args.task == "survival"
    assert multi_args.endpoint == "OS"


def test_endpoint_pfi_selects_pfi_columns(tmp_path):
    graph_dir = tmp_path / "graphs"
    _write_graph(graph_dir, "TCGA-AA-0001")
    survival = pd.DataFrame(
        {
            "OS": [0],
            "OS.time": [365.0],
            "PFI": [1],
            "PFI.time": [730.0],
        },
        index=["TCGA-AA-0001"],
    )
    dataset = HierarchicalDataset(
        str(graph_dir),
        ["TCGA-AA-0001"],
        survival,
        endpoint="PFI",
    )
    package = dataset[0]
    assert float(package["event"]) == 1.0
    assert float(package["time"]) == pytest.approx(730.0 / 365.0)

    os_dataset = HierarchicalDataset(
        str(graph_dir),
        ["TCGA-AA-0001"],
        survival,
    )
    os_package = os_dataset[0]
    assert float(os_package["event"]) == 0.0
    assert float(os_package["time"]) == pytest.approx(1.0)

    cfg = build_config(
        str(tmp_path),
        "PRAD",
        num_pathways=2,
        output_suffix="unit",
        endpoint="pfi",
    )
    assert cfg["endpoint"] == "PFI"
    assert cfg["task"] == "survival"
    assert cfg["loss"] == "cox"


def test_unknown_endpoint_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown survival endpoint"):
        resolve_survival_endpoint("DFS")
    with pytest.raises(ValueError, match="Unknown survival endpoint"):
        build_config(
            str(tmp_path),
            "PRAD",
            num_pathways=2,
            endpoint="PFS",
        )


def test_classification_task_does_not_read_survival_columns(tmp_path):
    processed = tmp_path / "data" / "processed" / "PRAD_cls"
    graph_dir = processed / "hierarchical_patient_data"
    _write_graph(graph_dir, "TCGA-AA-0001-01")
    labels = pd.DataFrame(
        {
            "sample_id": ["TCGA-AA-0001-01"],
            "patient_id": ["TCGA-AA-0001"],
            "label": [1.0],
            "sample_type": ["Primary Tumor"],
        }
    )
    labels.to_csv(processed / "sample_labels.csv", index=False)
    (processed / "id_mappings.json").write_text(
        '{"pathway_id_to_idx": {"p1": 0, "p2": 1}}'
    )
    survival = processed / "patient_survival.csv"
    survival.write_text("patient_id,OS,OS.time\nTCGA-AA-0001,1,10\n")

    cfg = build_config(
        str(tmp_path),
        "PRAD",
        task="classification",
        output_suffix="unit",
        endpoint="PFI",
    )
    assert cfg["task"] == "classification"
    assert cfg["loss"] == "bce_with_logits"
    assert cfg["endpoint"] is None
    assert "survival_data_path" not in cfg
    assert cfg["output_dir"].endswith("prad_unit_cls")
    assert "pfi" not in Path(cfg["output_dir"]).name

    loaded = load_classification_samples(cfg)
    assert list(loaded["sample_id"]) == ["TCGA-AA-0001-01"]

    dataset = ClassificationDataset(
        cfg["data_path"],
        ["TCGA-AA-0001-01"],
        {"TCGA-AA-0001-01": 1.0},
        {"TCGA-AA-0001-01": "TCGA-AA-0001"},
    )
    package = dataset[0]
    assert "label" in package
    assert "time" not in package
    assert "event" not in package
    assert float(package["clinical_features"].abs().sum()) == 0.0


def test_pfi_output_naming_differs_from_os(tmp_path):
    os_cfg = build_config(
        str(tmp_path),
        "PRAD",
        num_pathways=2,
        output_suffix="unit",
        endpoint="OS",
    )
    pfi_cfg = build_config(
        str(tmp_path),
        "PRAD",
        num_pathways=2,
        output_suffix="unit",
        endpoint="PFI",
    )
    assert os_cfg["output_dir"] != pfi_cfg["output_dir"]
    assert os_cfg["output_dir"].endswith("prad_unit")
    assert pfi_cfg["output_dir"].endswith("prad_unit_pfi")

    cls_cfg = build_config(
        str(tmp_path),
        "PRAD",
        task="classification",
        num_pathways=2,
        output_suffix="unit",
        endpoint="PFI",
    )
    assert cls_cfg["output_dir"].endswith("prad_unit_cls")


def test_attach_pfi_keeps_os_columns(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    existing = pd.DataFrame(
        {"OS": [0, 1], "OS.time": [100, 200]},
        index=["TCGA-AA-0001", "TCGA-AA-0002"],
    )
    existing.to_csv(processed / "patient_survival.csv")
    raw = tmp_path / "PRAD_survival.txt"
    pd.DataFrame(
        {
            "sample": ["TCGA-AA-0001-01", "TCGA-AA-0002-01", "TCGA-AA-0001-11"],
            "_PATIENT": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0001"],
            "OS": [0, 1, 0],
            "OS.time": [100, 200, 50],
            "PFI": [1, 0, 1],
            "PFI.time": [40, 200, 10],
        }
    ).to_csv(raw, sep="\t", index=False)

    updated = attach_survival_endpoints(processed, raw, endpoints=("PFI",))
    saved = pd.read_csv(processed / "patient_survival.csv", index_col=0)
    assert list(saved.columns) == ["OS", "OS.time", "PFI", "PFI.time"]
    assert list(saved["OS"]) == [0, 1]
    assert list(saved["OS.time"]) == [100, 200]
    assert list(saved["PFI"]) == [1, 0]
    assert list(saved["PFI.time"]) == [40, 200]
    assert int((updated["PFI"] == 1).sum()) == 1


def test_independent_survival_keeps_pfi_when_present(tmp_path):
    prep = DataPreparation(
        "PRAD",
        raw_data_base_dir=tmp_path / "raw",
        processed_data_base_dir=tmp_path / "processed",
    )
    parsed = prep._parse_independent_survival(
        pd.DataFrame(
            {
                "sample": ["TCGA-A1-A0SB-01", "TCGA-A1-A0SD-01"],
                "OS": [0, 1],
                "OS.time": [15, 40],
                "PFI": [1, 0],
                "PFI.time": [12, 40],
            }
        )
    )
    assert list(parsed.columns) == ["OS", "OS.time", "PFI", "PFI.time"]
    assert parsed.loc["TCGA-A1-A0SB", "OS"] == 0
    assert parsed.loc["TCGA-A1-A0SB", "PFI"] == 1
    assert parsed.loc["TCGA-A1-A0SB", "PFI.time"] == 12
