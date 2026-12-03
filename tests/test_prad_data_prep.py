"""Clinical-prep regressions that do not need TCGA matrices."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from data_processing.build_hetero_graph import HierarchicalGraphBuilder  # noqa: E402
from data_processing.data_preparation import DataPreparation  # noqa: E402


def _prep(tmp_path: Path) -> DataPreparation:
    return DataPreparation(
        "PRAD",
        raw_data_base_dir=tmp_path / "raw",
        processed_data_base_dir=tmp_path / "processed",
    )


def test_survival_filter_runs_before_patient_dedup(tmp_path):
    prep = _prep(tmp_path)
    by_sample = pd.DataFrame(
        {
            "sample": [
                "TCGA-A1-A0SB-01",
                "TCGA-A1-A0SB-06",
                "TCGA-A1-A0SD-01",
                "TCGA-A1-A0SE-01",
            ],
            "OS": [1, 0, 2, 1],
            "OS.time": [0, 15, 100, -5],
        }
    )
    parsed = prep._parse_independent_survival(by_sample)
    assert list(parsed.index) == ["TCGA-A1-A0SB"]
    assert parsed.loc["TCGA-A1-A0SB", "OS"] == 0
    assert parsed.loc["TCGA-A1-A0SB", "OS.time"] == 15

    by_patient = pd.DataFrame(
        {
            "_PATIENT": ["TCGA-A1-A0SB", "TCGA-A1-A0SB"],
            "OS": [np.nan, 1],
            "OS.time": [np.nan, 40],
        }
    )
    parsed_patient = prep._parse_independent_survival(by_patient)
    assert list(parsed_patient.index) == ["TCGA-A1-A0SB"]
    assert parsed_patient.loc["TCGA-A1-A0SB", "OS"] == 1
    assert parsed_patient.loc["TCGA-A1-A0SB", "OS.time"] == 40
    assert parsed_patient["OS"].dtype.kind in "iu"

    with_missing_id = pd.DataFrame(
        {
            "_PATIENT": [np.nan, "TCGA-A1-A0SF"],
            "OS": [1, 0],
            "OS.time": [10, 12],
        }
    )
    parsed_missing = prep._parse_independent_survival(with_missing_id)
    assert list(parsed_missing.index) == ["TCGA-A1-A0SF"]
    assert parsed_missing.loc["TCGA-A1-A0SF", "OS"] == 0
    assert parsed_missing["OS"].dtype.kind in "iu"


def test_survival_table_without_id_column_fails(tmp_path):
    prep = _prep(tmp_path)
    with pytest.raises(ValueError, match="_PATIENT"):
        prep._parse_independent_survival(pd.DataFrame({"OS": [1], "OS.time": [10]}))


def test_clinical_feature_csv_is_not_a_symlink(tmp_path):
    prep = _prep(tmp_path)
    raw_path = prep.processed_data_dir / "patient_clinical_features_raw.csv"
    features_path = prep.processed_data_dir / "patient_clinical_features.csv"
    raw_path.write_text("SENTINEL\n")
    features_path.symlink_to(raw_path.name)

    features = pd.DataFrame(
        {"pathologic_T": ["T2c"], "residual_tumor": ["R1"]},
        index=["TCGA-AA-0001"],
    )
    prep._save_clinical_feature_files(features)

    assert raw_path.is_file() and not raw_path.is_symlink()
    assert features_path.is_file() and not features_path.is_symlink()
    assert raw_path.resolve() != features_path.resolve()
    saved_raw = pd.read_csv(raw_path, index_col=0)
    assert saved_raw.loc["TCGA-AA-0001", "residual_tumor"] == "R1"
    features_path.write_text("clobber\n")
    assert pd.read_csv(raw_path, index_col=0).loc["TCGA-AA-0001", "pathologic_T"] == "T2c"


def _prad_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age_at_initial_pathologic_diagnosis": [60, 70, 65],
            "gender": ["MALE", "MALE", "MALE"],
            "pathologic_T": ["T2c", "T3a", "T2a"],
            "pathologic_N": ["N1", "N0", "N0"],
            "gleason_score": [7, 9, 6],
            "psa_value": [5.2, 10.0, 4.0],
            "residual_tumor": ["R1", "R0", "R0"],
            "zone_of_origin": ["Peripheral Zone", "nan", np.nan],
        },
        index=["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"],
    )


def test_zone_of_origin_is_not_ordinal(tmp_path):
    builder = HierarchicalGraphBuilder(str(tmp_path), str(tmp_path), dataset_name="PRAD")
    simplified = builder._simplify_prad_features(_prad_raw())
    assert "is_female" not in simplified.columns
    assert "zone_of_origin" not in simplified.columns
    zone_cols = [col for col in simplified.columns if str(col).startswith("zone_of_origin_")]
    assert zone_cols == ["zone_of_origin_Peripheral_Zone"]
    assert simplified.loc["TCGA-AA-0001", "zone_of_origin_Peripheral_Zone"] == 1
    assert simplified.loc["TCGA-AA-0002", zone_cols].sum() == 0
    assert simplified.loc["TCGA-AA-0003", zone_cols].sum() == 0
    assert simplified.loc["TCGA-AA-0001", "T_stage"] == 2
    assert simplified.loc["TCGA-AA-0002", "T_stage"] == 3

    padded = _prad_raw()
    padded.loc["TCGA-AA-0001", "pathologic_T"] = " T2c "
    padded.loc["TCGA-AA-0001", "pathologic_N"] = " N1 "
    padded.loc["TCGA-AA-0001", "residual_tumor"] = " R1 "
    padded_simplified = builder._simplify_prad_features(padded)
    assert padded_simplified.loc["TCGA-AA-0001", "T_stage"] == 2
    assert padded_simplified.loc["TCGA-AA-0001", "N_stage"] == 1
    assert padded_simplified.loc["TCGA-AA-0001", "residual_tumor"] == 1


def _rebuild(directory: Path, dataset: str) -> None:
    builder = HierarchicalGraphBuilder(str(directory), str(directory), dataset_name=dataset)
    builder.load_data()
    builder.save_auxiliary_files(list(builder.patient_features.index))


def test_second_graph_build_does_not_clobber_raw_clinical(tmp_path):
    raw_path = tmp_path / "patient_clinical_features_raw.csv"
    features_path = tmp_path / "patient_clinical_features.csv"
    _prad_raw().to_csv(raw_path)
    features_path.symlink_to(raw_path.name)

    _rebuild(tmp_path, "PRAD")
    _rebuild(tmp_path, "PRAD")

    preserved = pd.read_csv(raw_path, index_col=0)
    assert list(preserved["pathologic_T"]) == ["T2c", "T3a", "T2a"]
    assert set(preserved["residual_tumor"]) == {"R0", "R1"}
    assert "gender" in preserved.columns
    assert not features_path.is_symlink()

    simplified = pd.read_csv(features_path, index_col=0)
    assert simplified.loc["TCGA-AA-0001", "T_stage"] == 2
    assert simplified.loc["TCGA-AA-0002", "T_stage"] == 3
    assert simplified.loc["TCGA-AA-0001", "N_stage"] == 1
    assert simplified.loc["TCGA-AA-0001", "residual_tumor"] == 1
    assert "is_female" not in simplified.columns
    assert "zone_of_origin" not in simplified.columns
    assert simplified.loc["TCGA-AA-0001", "zone_of_origin_Peripheral_Zone"] == 1
    assert simplified.loc["TCGA-AA-0002", "zone_of_origin_Peripheral_Zone"] == 0


def test_second_brca_build_still_sees_raw_gender(tmp_path):
    raw = pd.DataFrame(
        {
            "age_at_initial_pathologic_diagnosis": [55],
            "gender": ["FEMALE"],
        },
        index=["TCGA-BB-0001"],
    )
    raw_path = tmp_path / "patient_clinical_features_raw.csv"
    features_path = tmp_path / "patient_clinical_features.csv"
    raw.to_csv(raw_path)
    features_path.symlink_to(raw_path.name)

    _rebuild(tmp_path, "BRCA")
    _rebuild(tmp_path, "BRCA")

    preserved = pd.read_csv(raw_path, index_col=0)
    assert preserved.loc["TCGA-BB-0001", "gender"] == "FEMALE"
    simplified = pd.read_csv(features_path, index_col=0)
    assert simplified.loc["TCGA-BB-0001", "is_female"] == 1
    assert not features_path.is_symlink()
