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
from core.survival_endpoint import (  # noqa: E402
    resolve_survival_endpoint,
    supported_survival_endpoints,
)
from data_processing.attach_survival_endpoints import (  # noqa: E402
    attach_survival_endpoints,
    parse_args as parse_attach_args,
    parse_endpoint_table,
    survival_file_candidates,
)
from data_processing.data_preparation import (  # noqa: E402
    DataPreparation,
    standardize_patient_id,
)
from training.fold_train import (  # noqa: E402
    build_config,
    load_aligned_patient_ids,
    load_classification_samples,
)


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


def _write_survival_cohort(tmp_path: Path, survival: pd.DataFrame) -> dict:
    processed = tmp_path / "data" / "processed" / "PRAD"
    graph_dir = processed / "hierarchical_patient_data"
    clinical = pd.DataFrame(
        {"age": [60.0] * len(survival)},
        index=survival.index.astype(str),
    )
    processed.mkdir(parents=True, exist_ok=True)
    survival.to_csv(processed / "patient_survival.csv")
    clinical.to_csv(processed / "patient_clinical_features.csv")
    (processed / "id_mappings.json").write_text(
        '{"pathway_id_to_idx": {"p1": 0, "p2": 1}}'
    )
    for patient_id in survival.index.astype(str):
        _write_graph(graph_dir, patient_id)
    return build_config(str(tmp_path), "PRAD", num_pathways=2, output_suffix="unit")


def test_supported_endpoints_are_os_and_pfi():
    assert tuple(supported_survival_endpoints()) == ("OS", "PFI")


def test_missing_pfi_columns_raise(tmp_path):
    graph_dir = tmp_path / "graphs"
    _write_graph(graph_dir, "TCGA-AA-0001")
    survival = pd.DataFrame(
        {"OS": [0], "OS.time": [365.0]},
        index=["TCGA-AA-0001"],
    )
    with pytest.raises(KeyError, match="PFI"):
        HierarchicalDataset(
            str(graph_dir),
            ["TCGA-AA-0001"],
            survival,
            endpoint="PFI",
        )

    cfg = _write_survival_cohort(tmp_path, survival)
    cfg["endpoint"] = "PFI"
    with pytest.raises(KeyError, match="PFI"):
        load_aligned_patient_ids(cfg)


def test_invalid_pfi_rows_are_filtered_and_rejected(tmp_path):
    survival = pd.DataFrame(
        {
            "OS": [0, 1, 0, 1],
            "OS.time": [100.0, 200.0, 300.0, 400.0],
            "PFI": [1, pd.NA, 2, 0],
            "PFI.time": [40.0, 50.0, 60.0, 0.0],
        },
        index=["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003", "TCGA-AA-0004"],
    )
    cfg = _write_survival_cohort(tmp_path / "cohort", survival)
    cfg["endpoint"] = "PFI"
    patient_ids, filtered, _ = load_aligned_patient_ids(cfg)
    assert list(patient_ids) == ["TCGA-AA-0001"]
    assert list(filtered.index.astype(str)) == ["TCGA-AA-0001"]

    graph_dir = tmp_path / "graphs"
    _write_graph(graph_dir, "TCGA-AA-0002")
    with pytest.raises(ValueError, match="invalid PFI"):
        HierarchicalDataset(
            str(graph_dir),
            ["TCGA-AA-0002"],
            survival,
            endpoint="PFI",
        )


def test_pfi_labels_flow_through_aligned_loader(tmp_path):
    survival = pd.DataFrame(
        {
            "OS": [0, 1],
            "OS.time": [365.0, 730.0],
            "PFI": [1, 0],
            "PFI.time": [100.0, 200.0],
        },
        index=["TCGA-AA-0001", "TCGA-AA-0002"],
    )
    cfg = _write_survival_cohort(tmp_path, survival)
    cfg["endpoint"] = "PFI"
    patient_ids, survival_df, _ = load_aligned_patient_ids(cfg)
    assert set(patient_ids) == {"TCGA-AA-0001", "TCGA-AA-0002"}

    dataset = HierarchicalDataset(
        cfg["data_path"],
        ["TCGA-AA-0001"],
        survival_df,
        endpoint="PFI",
    )
    package = dataset[0]
    assert float(package["event"]) == 1.0
    assert float(package["time"]) == pytest.approx(100.0 / 365.0)
    assert float(package["event"]) != float(survival_df.loc["TCGA-AA-0001", "OS"])


def test_independent_survival_nan_invalid_pfi_and_prefers_valid_row(tmp_path):
    prep = DataPreparation(
        "PRAD",
        raw_data_base_dir=tmp_path / "raw",
        processed_data_base_dir=tmp_path / "processed",
    )
    parsed = prep._parse_independent_survival(
        pd.DataFrame(
            {
                "sample": [
                    "TCGA-A1-A0SB-01",
                    "TCGA-A1-A0SB-06",
                    "TCGA-A1-A0SD-01",
                ],
                "OS": [0, 0, 1],
                "OS.time": [15, 20, 40],
                "PFI": [pd.NA, 1, 3],
                "PFI.time": [pd.NA, 12, -4],
            }
        )
    )
    assert parsed.loc["TCGA-A1-A0SB", "OS"] == 0
    assert parsed.loc["TCGA-A1-A0SB", "PFI"] == 1
    assert parsed.loc["TCGA-A1-A0SB", "PFI.time"] == 12
    assert parsed.loc["TCGA-A1-A0SD", "OS"] == 1
    assert pd.isna(parsed.loc["TCGA-A1-A0SD", "PFI"])
    assert pd.isna(parsed.loc["TCGA-A1-A0SD", "PFI.time"])


def test_standardize_patient_id_strips_whitespace_and_blanks():
    assert standardize_patient_id(" TCGA-AA-0001 ") == "TCGA-AA-0001"
    assert standardize_patient_id("   ") == ""
    parsed = parse_endpoint_table(
        pd.DataFrame(
            {
                "_PATIENT": [" TCGA-AA-0001 ", "", "   ", "TCGA-AA-0002"],
                "PFI": [1, 0, 1, 0],
                "PFI.time": [10, 11, 12, 13],
            }
        ),
        "PFI",
    )
    assert list(parsed.index) == ["TCGA-AA-0001", "TCGA-AA-0002"]


def test_survival_file_candidates_use_raw_folder_mapping():
    coad = [str(path) for path in survival_file_candidates("COAD")]
    kirc = [str(path) for path in survival_file_candidates("KIRC")]
    ov = [str(path) for path in survival_file_candidates("OV")]
    lihc = [str(path) for path in survival_file_candidates("LIHC")]
    assert any(path.endswith("/Colon/COAD_survival.txt") for path in coad)
    assert any(path.endswith("/Kidney/KIRC_survival.txt") for path in kirc)
    assert any(path.endswith("/Ovarian/OV_survival.txt") for path in ov)
    assert any(path.endswith("/liver/LIHC_survival.txt") for path in lihc)


def test_attach_missing_patient_writes_nan_unless_required(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    existing = pd.DataFrame(
        {"OS": [0, 1], "OS.time": [812, 200]},
        index=["TCGA-OL-A66H", "TCGA-AA-0002"],
    )
    existing.to_csv(processed / "patient_survival.csv")
    raw = tmp_path / "BRCA_survival.txt"
    pd.DataFrame(
        {
            "sample": ["TCGA-OL-A66H-01", "TCGA-AA-0002-01"],
            "_PATIENT": ["TCGA-OL-A66H", "TCGA-AA-0002"],
            "OS": [0, 1],
            "OS.time": [812, 200],
            "PFI": [0, 1],
            "PFI.time": [pd.NA, 40],
        }
    ).to_csv(raw, sep="\t", index=False)

    with pytest.raises(ValueError, match="no valid PFI"):
        attach_survival_endpoints(
            processed,
            raw,
            endpoints=("PFI",),
            allow_missing=False,
        )

    updated = attach_survival_endpoints(
        processed,
        raw,
        endpoints=("PFI",),
        allow_missing=True,
    )
    saved = pd.read_csv(processed / "patient_survival.csv", index_col=0)
    assert list(saved["OS"]) == [0, 1]
    assert list(saved["OS.time"]) == [812, 200]
    assert pd.isna(saved.loc["TCGA-OL-A66H", "PFI"])
    assert pd.isna(saved.loc["TCGA-OL-A66H", "PFI.time"])
    assert int(saved.loc["TCGA-AA-0002", "PFI"]) == 1
    assert int(updated["PFI"].isna().sum()) == 1

    args = parse_attach_args(["--dataset", "BRCA", "--allow-missing"])
    assert args.allow_missing is True
    strict = parse_attach_args(["--dataset", "BRCA", "--require-complete"])
    assert strict.require_complete is True


def test_attach_requires_os_columns(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame({"PFI": [1]}, index=["TCGA-AA-0001"]).to_csv(
        processed / "patient_survival.csv"
    )
    raw = tmp_path / "PRAD_survival.txt"
    pd.DataFrame(
        {
            "_PATIENT": ["TCGA-AA-0001"],
            "PFI": [1],
            "PFI.time": [10],
        }
    ).to_csv(raw, sep="\t", index=False)
    with pytest.raises(ValueError, match="OS and OS.time"):
        attach_survival_endpoints(processed, raw, endpoints=("PFI",))


def test_attach_os_endpoint_does_not_rewrite(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    existing = pd.DataFrame(
        {"OS": [0], "OS.time": [100]},
        index=["TCGA-AA-0001"],
    )
    path = processed / "patient_survival.csv"
    existing.to_csv(path)
    before = path.read_text()
    raw = tmp_path / "PRAD_survival.txt"
    pd.DataFrame(
        {
            "_PATIENT": ["TCGA-AA-0001"],
            "OS": [1],
            "OS.time": [50],
            "PFI": [1],
            "PFI.time": [10],
        }
    ).to_csv(raw, sep="\t", index=False)

    updated = attach_survival_endpoints(processed, raw, endpoints=("OS",))
    assert path.read_text() == before
    assert list(updated["OS"]) == [0]
    assert "PFI" not in updated.columns
