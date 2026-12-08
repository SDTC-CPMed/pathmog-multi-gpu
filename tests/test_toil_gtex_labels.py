"""CPU tests for the Toil GTEx label and donor rules."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from data_processing.prepare_toil_gtex import select_toil_labels, toil_donor_id  # noqa: E402


def test_gtex_and_tcga_donors_stay_distinct():
    assert toil_donor_id("TCGA-EJ-7312-01A") == "TCGA-EJ-7312"
    assert toil_donor_id("GTEX-1117F-0226-SM-5GZWT") == "GTEX-1117F"
    assert toil_donor_id("TCGA-EJ-7312-01") != toil_donor_id("GTEX-1117F-0226-SM-5GZWT")


def test_select_keeps_tumor_and_gtex_normal_only():
    phenotype = pd.DataFrame(
        [
            ["TCGA-EJ-7312-01", "Prostate", "Primary Tumor", "TCGA"],
            ["TCGA-EJ-7312-11", "Prostate", "Solid Tissue Normal", "TCGA"],
            ["TCGA-EJ-7315-06", "Prostate", "Metastatic", "TCGA"],
            ["GTEX-1117F-0226-SM-5GZWT", "Prostate", "Normal Tissue", "GTEX"],
            ["GTEX-1117F-2826-SM-5GZXL", "Prostate", "Normal Tissue", "GTEX"],
            ["TCGA-AA-0001-01", "Colon", "Primary Tumor", "TCGA"],
        ],
        columns=["sample", "_primary_site", "_sample_type", "_study"],
    ).set_index("sample", drop=False)
    labels = select_toil_labels(phenotype, "Prostate")
    assert set(labels["sample_id"]) == {
        "TCGA-EJ-7312-01",
        "GTEX-1117F-0226-SM-5GZWT",
        "GTEX-1117F-2826-SM-5GZXL",
    }
    donors = dict(zip(labels["sample_id"], labels["patient_id"]))
    assert donors["GTEX-1117F-0226-SM-5GZWT"] == donors["GTEX-1117F-2826-SM-5GZXL"]
    assert int(labels.loc[labels["sample_id"] == "TCGA-EJ-7312-01", "label"].iloc[0]) == 1
    assert set(labels.loc[labels["label"] == 0, "sample_type"]) == {"Normal Tissue"}
