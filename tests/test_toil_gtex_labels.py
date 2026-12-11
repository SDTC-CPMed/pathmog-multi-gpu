"""CPU tests for Toil GTEx labels, symbol collapse, and --cls-dirname."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from data_processing.prepare_classification import ADJACENT_NORMAL_NOTE  # noqa: E402
from data_processing.prepare_toil_gtex import (  # noqa: E402
    GTEX_HEALTHY_NOTE,
    POOLED_NORMAL_NOTE,
    collapse_to_symbols,
    default_output_dir as toil_default_output_dir,
    load_symbol_map,
    main as prepare_toil_main,
    prepare_toil_gtex,
    read_toil_expression,
    select_toil_labels,
    toil_donor_id,
)
from training.fold_train import build_config, load_classification_samples  # noqa: E402
from training.hparam_search import default_output_dir, parse_args  # noqa: E402


def test_gtex_and_tcga_donors_stay_distinct():
    assert toil_donor_id("TCGA-EJ-7312-01A") == "TCGA-EJ-7312"
    assert toil_donor_id("GTEX-1117F-0226-SM-5GZWT") == "GTEX-1117F"
    assert toil_donor_id("TCGA-EJ-7312-01") != toil_donor_id("GTEX-1117F-0226-SM-5GZWT")


def _phenotype_rows():
    return pd.DataFrame(
        [
            ["TCGA-EJ-7312-01", " Prostate ", " Primary Tumor ", " TCGA ", "Prostate Adenocarcinoma"],
            ["TCGA-EJ-7312-11", "Prostate", "Solid Tissue Normal", "TCGA", "Prostate Adenocarcinoma"],
            ["TCGA-EJ-7315-06", "Prostate", "Metastatic", "TCGA", "Prostate Adenocarcinoma"],
            ["bad/id", "Prostate", "Primary Tumor", "TCGA", "Prostate Adenocarcinoma"],
            ["GTEX-1117F-0226-SM-5GZWT", "Prostate", "Normal Tissue", "GTEX", "Prostate"],
            ["GTEX-1117F-2826-SM-5GZXL", "Prostate", "Normal Tissue", "GTEX", "Prostate"],
            ["TCGA-AA-0001-01", "Colon", "Primary Tumor", "TCGA", "Colon Adenocarcinoma"],
            ["TCGA-LU-0001-01", "Lung", "Primary Tumor", "TCGA", "Lung Adenocarcinoma"],
            ["TCGA-LU-0002-01", "Lung", "Primary Tumor", "TCGA", "Lung Squamous Cell Carcinoma"],
            ["GTEX-LUNG-0226-SM-0001", "Lung", "Normal Tissue", "GTEX", "Lung"],
        ],
        columns=["sample", "_primary_site", "_sample_type", "_study", "detailed_category"],
    ).set_index("sample", drop=False)


def test_select_keeps_tumor_and_gtex_normal_only():
    labels = select_toil_labels(_phenotype_rows(), "Prostate")
    assert set(labels["sample_id"]) == {
        "TCGA-EJ-7312-01",
        "GTEX-1117F-0226-SM-5GZWT",
        "GTEX-1117F-2826-SM-5GZXL",
    }
    donors = dict(zip(labels["sample_id"], labels["patient_id"]))
    assert donors["GTEX-1117F-0226-SM-5GZWT"] == donors["GTEX-1117F-2826-SM-5GZXL"]
    assert int(labels.loc[labels["sample_id"] == "TCGA-EJ-7312-01", "label"].iloc[0]) == 1
    assert set(labels.loc[labels["label"] == 0, "sample_type"]) == {"Normal Tissue"}


def test_select_pools_adjacent_normal_with_gtex():
    labels = select_toil_labels(_phenotype_rows(), "Prostate", include_adjacent=True)
    assert "TCGA-EJ-7312-11" in set(labels["sample_id"])
    assert "TCGA-EJ-7315-06" not in set(labels["sample_id"])
    donors = dict(zip(labels["sample_id"], labels["patient_id"]))
    assert donors["TCGA-EJ-7312-01"] == donors["TCGA-EJ-7312-11"] == "TCGA-EJ-7312"
    adjacent = labels[labels["sample_id"] == "TCGA-EJ-7312-11"].iloc[0]
    assert int(adjacent["label"]) == 0
    assert adjacent["sample_type"] == "Solid Tissue Normal"
    assert set(labels.loc[labels["label"] == 0, "sample_type"]) == {
        "Normal Tissue",
        "Solid Tissue Normal",
    }


def test_pooled_adjacent_follows_the_chosen_disease():
    extra = pd.DataFrame(
        [
            ["TCGA-LU-0001-11", "Lung", "Solid Tissue Normal", "TCGA", "Lung Adenocarcinoma"],
            ["TCGA-LU-0002-11", "Lung", "Solid Tissue Normal", "TCGA", "Lung Squamous Cell Carcinoma"],
        ],
        columns=["sample", "_primary_site", "_sample_type", "_study", "detailed_category"],
    ).set_index("sample", drop=False)
    phenotype = pd.concat([_phenotype_rows(), extra])
    labels = select_toil_labels(
        phenotype,
        "Lung",
        tcga_disease="Lung Adenocarcinoma",
        include_adjacent=True,
    )
    assert set(labels["sample_id"]) == {
        "TCGA-LU-0001-01",
        "TCGA-LU-0001-11",
        "GTEX-LUNG-0226-SM-0001",
    }
    assert int(labels.loc[labels["sample_id"] == "TCGA-LU-0001-11", "label"].iloc[0]) == 0


def test_pooled_site_rejects_an_adjacent_only_second_disease():
    extra = pd.DataFrame(
        [
            [
                "TCGA-EJ-9999-11",
                "Prostate",
                "Solid Tissue Normal",
                "TCGA",
                "Other Prostate Disease",
            ]
        ],
        columns=["sample", "_primary_site", "_sample_type", "_study", "detailed_category"],
    ).set_index("sample", drop=False)
    phenotype = pd.concat([_phenotype_rows(), extra])
    with pytest.raises(ValueError, match="multiple TCGA diseases"):
        select_toil_labels(phenotype, "Prostate", include_adjacent=True)
    labels = select_toil_labels(phenotype, "Prostate")
    assert "TCGA-EJ-9999-11" not in set(labels["sample_id"])


def test_default_output_dir_names_the_pooled_cohort():
    assert toil_default_output_dir("PRAD", include_adjacent=True).name == "PRAD_pooled_cls"
    assert toil_default_output_dir("prad", include_adjacent=False).name == "PRAD_gtex_cls"


def test_cli_include_adjacent_flag(monkeypatch):
    seen = {}

    def _fake_prepare(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return Path("/tmp/unused-toil-output")

    monkeypatch.setattr(
        "data_processing.prepare_toil_gtex.prepare_toil_gtex",
        _fake_prepare,
    )
    prepare_toil_main(
        ["--dataset", "prad", "--primary-site", "Prostate", "--include-adjacent"]
    )
    assert seen["args"][0] == "prad"
    assert seen["kwargs"]["include_adjacent"] is True
    assert seen["kwargs"]["output_dir"] is None
    prepare_toil_main(["--dataset", "PRAD", "--primary-site", "Prostate"])
    assert seen["kwargs"]["include_adjacent"] is False


def test_sex_imbalance_warns(caplog):
    frame = _phenotype_rows().copy()
    frame["_gender"] = "Female"
    frame.loc[frame.index.astype(str).str.startswith("GTEX"), "_gender"] = "Male"
    with caplog.at_level("WARNING"):
        select_toil_labels(frame, "Prostate", include_adjacent=True)
    assert "Sex mix differs" in caplog.text
    assert "Sex-linked genes" in caplog.text


def test_select_requires_a_disease_when_a_site_pools_cohorts():
    phenotype = _phenotype_rows()
    with pytest.raises(ValueError, match="multiple TCGA diseases"):
        select_toil_labels(phenotype, "Lung")
    labels = select_toil_labels(phenotype, "Lung", tcga_disease="Lung Adenocarcinoma")
    assert set(labels["sample_id"]) == {
        "TCGA-LU-0001-01",
        "GTEX-LUNG-0226-SM-0001",
    }
    assert int(labels.loc[labels["sample_id"] == "TCGA-LU-0001-01", "label"].iloc[0]) == 1


def test_collapse_uses_bare_ensembl_and_keeps_the_highest_mean():
    expression = pd.DataFrame(
        {"S1": [1.0, 4.0, 2.0], "S2": [1.0, 4.0, 2.0]},
        index=["ENSG0001.9", "ENSG0001.9", "ENSG0002.4"],
    )
    symbols = pd.Series(["GENEA", "GENEB"], index=["ENSG0001.5", "ENSG0002.2"])
    collapsed = collapse_to_symbols(expression, symbols)
    assert list(collapsed.columns) == ["GENEA", "GENEB"]
    assert collapsed.loc["S1", "GENEA"] == pytest.approx(4.0)
    assert collapsed.loc["S1", "GENEB"] == pytest.approx(2.0)

    shared = pd.DataFrame(
        {"S1": [1.0, 8.0], "S2": [1.0, 8.0]},
        index=["ENSG0001.1", "ENSG0004.1"],
    )
    shared_symbols = pd.Series(["GENEA", "GENEA"], index=["ENSG0001.1", "ENSG0004.1"])
    one_symbol = collapse_to_symbols(shared, shared_symbols)
    assert list(one_symbol.columns) == ["GENEA"]
    assert one_symbol.loc["S1", "GENEA"] == pytest.approx(8.0)


def test_read_toil_expression_accepts_a_longer_tcga_aliquot(tmp_path):
    path = tmp_path / "TcgaTargetGtex_rsem_gene_tpm.gz"
    text = (
        "sample\tTCGA-AA-0001-01A\tGTEX-1117F-0226-SM-5GZWT\n"
        "ENSG0001.5\t1.5\t2.5\n"
    )
    with gzip.open(path, "wt") as handle:
        handle.write(text)
    frame = read_toil_expression(
        path,
        ["TCGA-AA-0001-01", "GTEX-1117F-0226-SM-5GZWT"],
    )
    assert list(frame.columns) == ["TCGA-AA-0001-01", "GTEX-1117F-0226-SM-5GZWT"]
    assert frame.loc["ENSG0001.5", "TCGA-AA-0001-01"] == pytest.approx(1.5)


def test_cls_dirname_is_rejected_for_survival_and_paths(tmp_path):
    survival = build_config(str(tmp_path), "PRAD", num_pathways=2, output_suffix="unit")
    assert survival["task"] == "survival"
    assert survival["data_path"].endswith("PRAD/hierarchical_patient_data")

    with pytest.raises(ValueError, match="only used for classification"):
        build_config(
            str(tmp_path),
            "PRAD",
            task="survival",
            cls_dirname="PRAD_gtex_cls",
            num_pathways=2,
        )
    for bad_name in ("", "   ", ".", "..", "../PRAD", "PRAD/gtex", "PRAD\\gtex"):
        with pytest.raises(ValueError):
            build_config(
                str(tmp_path),
                "PRAD",
                task="classification",
                cls_dirname=bad_name,
                num_pathways=2,
            )

    default_suffix = build_config(
        str(tmp_path),
        "PRAD",
        task="classification",
        cls_dirname="  PRAD_gtex_cls  ",
        num_pathways=2,
    )
    assert default_suffix["data_path"].endswith("PRAD_gtex_cls/hierarchical_patient_data")
    assert default_suffix["output_dir"].endswith("prad_gtex_cls")
    assert not default_suffix["output_dir"].endswith("prad_model_cls")

    explicit = build_config(
        str(tmp_path),
        "PRAD",
        task="classification",
        cls_dirname="PRAD_gtex_cls",
        output_suffix="unit",
        num_pathways=2,
    )
    assert explicit["output_dir"].endswith("prad_unit_cls")

    multi = build_config(
        str(tmp_path),
        "PRAD",
        task="classification",
        cls_dirname="PRAD_gtex_cls",
        output_suffix="multi_gpu",
        num_pathways=2,
    )
    assert multi["output_dir"].endswith("prad_gtex_cls")
    assert not multi["output_dir"].endswith("prad_multi_gpu_cls")


def test_train_clis_accept_cls_dirname(monkeypatch):
    from training.train import parse_args as parse_train
    from training.train_multi_gpu import parse_args as parse_multi

    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--task", "classification", "--cls-dirname", "PRAD_gtex_cls"],
    )
    assert parse_train().cls_dirname == "PRAD_gtex_cls"
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_multi_gpu", "--task", "classification", "--cls-dirname", "PRAD_gtex_cls"],
    )
    assert parse_multi().cls_dirname == "PRAD_gtex_cls"
    assert parse_args(["--cls-dirname", "PRAD_gtex_cls"]).cls_dirname == "PRAD_gtex_cls"
    hpo_dir = default_output_dir("PRAD", package_root=Path("/tmp/pathmog-hpo"), cls_dirname="PRAD_gtex_cls")
    assert hpo_dir.name == "prad_gtex_cls_hpo"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as handle:
            handle.write(text)
    else:
        path.write_text(text)


def _synthetic_toil(toil_dir: Path, kegg_dir: Path, *, adjacent_in_matrix: bool = False) -> None:
    _write_text(
        toil_dir / "TcgaTargetGTEX_phenotype.txt.gz",
        "\t".join(
            ["sample", "_primary_site", "_sample_type", "_study", "detailed_category"]
        )
        + "\n"
        + "\t".join(
            ["TCGA-AA-0001-01A", "Prostate", "Primary Tumor", "TCGA", "Prostate Adenocarcinoma"]
        )
        + "\n"
        + "\t".join(
            ["TCGA-AA-0001-11", "Prostate", "Solid Tissue Normal", "TCGA", "Prostate Adenocarcinoma"]
        )
        + "\n"
        + "\t".join(
            ["GTEX-1117F-0226-SM-5GZWT", "Prostate", "Normal Tissue", "GTEX", "Prostate"]
        )
        + "\n",
    )
    _write_text(
        toil_dir / "gencode.v23.annotation.gene.probemap",
        "id\tgene\n"
        "ENSG00000000001.5\tGENEA\n"
        "ENSG00000000002.2\tGENEB\n"
        "ENSG00000000003.1\tGENEC\n"
        "ENSG00000000004.1\tGENEA\n",
    )
    if adjacent_in_matrix:
        expression = (
            "sample\tTCGA-AA-0001-01A\tTCGA-AA-0001-11\tGTEX-1117F-0226-SM-5GZWT\n"
            "ENSG00000000001.9\t1.0\t1.0\t1.0\n"
            "ENSG00000000004.1\t9.0\t7.0\t8.0\n"
            "ENSG00000000002.4\t3.0\t3.0\t4.0\n"
            "ENSG00000000003.1\t2.0\t2.0\t2.0\n"
        )
    else:
        expression = (
            "sample\tTCGA-AA-0001-01A\tGTEX-1117F-0226-SM-5GZWT\n"
            "ENSG00000000001.9\t1.0\t1.0\n"
            "ENSG00000000004.1\t9.0\t8.0\n"
            "ENSG00000000002.4\t3.0\t4.0\n"
            "ENSG00000000003.1\t2.0\t2.0\n"
        )
    _write_text(toil_dir / "TcgaTargetGtex_rsem_gene_tpm.gz", expression)
    kegg_dir.mkdir(parents=True, exist_ok=True)
    (kegg_dir / "human_pathways.txt").write_text("hsa00010\tGlycolysis\n")
    (kegg_dir / "hsa00010_genes.txt").write_text(
        "entrez_id\tgene_symbol\n1\tGENEA\n2\tGENEB\n3\tGENEC\n"
    )
    (kegg_dir / "hsa00010.xml").write_text(
        """<?xml version="1.0"?>
<pathway name="path:hsa00010" org="hsa" number="00010">
  <entry id="1" name="hsa:1" type="gene"><graphics name="GENEA"/></entry>
  <entry id="2" name="hsa:2" type="gene"><graphics name="GENEB"/></entry>
  <relation entry1="1" entry2="2" type="PPrel"><subtype name="activation"/></relation>
</pathway>
"""
    )


def test_prepare_toil_gtex_writes_graphs_and_loads(tmp_path, caplog):
    toil_dir = tmp_path / "toil"
    kegg_dir = tmp_path / "kegg_data"
    project = tmp_path / "proj"
    output_dir = project / "data" / "processed" / "PRAD_gtex_cls"
    _synthetic_toil(toil_dir, kegg_dir)
    with caplog.at_level("INFO"):
        prepare_toil_gtex(
            "PRAD",
            "Prostate",
            toil_dir=toil_dir,
            output_dir=output_dir,
            kegg_dir=kegg_dir,
        )
    assert ADJACENT_NORMAL_NOTE not in caplog.text
    assert GTEX_HEALTHY_NOTE in caplog.text

    mappings = json.loads((output_dir / "id_mappings.json").read_text())
    assert (output_dir / "pathway_structures.json").is_file()
    assert set(mappings["sample_id_to_idx"]) == {
        "TCGA-AA-0001-01",
        "GTEX-1117F-0226-SM-5GZWT",
    }
    assert "TCGA-AA-0001-11" not in mappings["sample_id_to_idx"]

    labels = pd.read_csv(output_dir / "sample_labels.csv")
    expression = pd.read_csv(output_dir / "sample_gene_expression.csv", index_col=0)
    assert expression.loc["TCGA-AA-0001-01", "GENEA"] == pytest.approx(9.0)
    cnv = pd.read_csv(output_dir / "sample_gene_cnv.csv", index_col=0)
    mutation = pd.read_csv(output_dir / "sample_gene_mutation.csv", index_col=0)
    assert float(np.abs(cnv.to_numpy()).sum()) == 0.0
    assert float(np.abs(mutation.to_numpy()).sum()) == 0.0

    for sample_id in labels["sample_id"]:
        package = torch.load(
            output_dir / "hierarchical_patient_data" / f"{sample_id}.pt",
            weights_only=False,
        )
        features = package["intra_pathway_graphs"][0]["gene"].x
        assert features.shape[1] == 3
        assert torch.count_nonzero(features[:, 1]) == 0
        assert torch.count_nonzero(features[:, 2]) == 0
        assert torch.count_nonzero(features[:, 0]) > 0

    cfg = build_config(
        str(project),
        "PRAD",
        task="classification",
        cls_dirname="PRAD_gtex_cls",
        output_suffix="unit",
    )
    loaded = load_classification_samples(cfg)
    assert set(loaded["sample_id"]) == set(labels["sample_id"])
    assert set(int(value) for value in loaded["label"]) == {0, 1}


def test_prepare_pooled_writes_the_adjacent_graph(tmp_path, caplog):
    toil_dir = tmp_path / "toil"
    kegg_dir = tmp_path / "kegg_data"
    output_dir = tmp_path / "PRAD_pooled_cls"
    _synthetic_toil(toil_dir, kegg_dir, adjacent_in_matrix=True)
    with caplog.at_level("INFO"):
        prepare_toil_gtex(
            "PRAD",
            "Prostate",
            toil_dir=toil_dir,
            output_dir=output_dir,
            kegg_dir=kegg_dir,
            include_adjacent=True,
        )
    assert POOLED_NORMAL_NOTE in caplog.text
    labels = pd.read_csv(output_dir / "sample_labels.csv")
    adjacent = labels[labels["sample_id"] == "TCGA-AA-0001-11"].iloc[0]
    assert int(adjacent["label"]) == 0
    assert adjacent["patient_id"] == "TCGA-AA-0001"
    graph = output_dir / "hierarchical_patient_data" / "TCGA-AA-0001-11.pt"
    assert graph.is_file()


def test_pooled_note_waits_for_samples_that_remain(tmp_path, caplog):
    toil_dir = tmp_path / "toil"
    kegg_dir = tmp_path / "kegg_data"
    output_dir = tmp_path / "PRAD_pooled_cls"
    _synthetic_toil(toil_dir, kegg_dir, adjacent_in_matrix=False)
    with caplog.at_level("INFO"):
        prepare_toil_gtex(
            "PRAD",
            "Prostate",
            toil_dir=toil_dir,
            output_dir=output_dir,
            kegg_dir=kegg_dir,
            include_adjacent=True,
        )
    assert "no solid tissue normal rows remained after filtering" in caplog.text
    assert POOLED_NORMAL_NOTE not in caplog.text
    assert GTEX_HEALTHY_NOTE in caplog.text
    labels = pd.read_csv(output_dir / "sample_labels.csv")
    assert "TCGA-AA-0001-11" not in set(labels["sample_id"])


def test_pooled_without_gtex_is_rejected(tmp_path, caplog):
    toil_dir = tmp_path / "toil"
    kegg_dir = tmp_path / "kegg_data"
    _synthetic_toil(toil_dir, kegg_dir, adjacent_in_matrix=True)
    phenotype = toil_dir / "TcgaTargetGTEX_phenotype.txt.gz"
    kept = [
        line
        for line in gzip.open(phenotype, "rt").read().splitlines()
        if "GTEX" not in line
    ]
    _write_text(phenotype, "\n".join(kept) + "\n")
    with caplog.at_level("INFO"):
        with pytest.raises(ValueError, match="no GTEx normal tissue"):
            prepare_toil_gtex(
                "PRAD",
                "Prostate",
                toil_dir=toil_dir,
                output_dir=tmp_path / "PRAD_pooled_cls",
                kegg_dir=kegg_dir,
                include_adjacent=True,
            )
    assert POOLED_NORMAL_NOTE not in caplog.text


def test_prepare_refuses_a_blank_dataset_and_a_survival_directory(tmp_path):
    with pytest.raises(ValueError, match="dataset is required"):
        prepare_toil_gtex("  ", "Prostate", toil_dir=tmp_path, output_dir=tmp_path / "out")
    destination = tmp_path / "PRAD"
    destination.mkdir()
    (destination / "patient_survival.csv").write_text("patient_id,OS\n")
    with pytest.raises(ValueError, match="patient_survival.csv"):
        prepare_toil_gtex(
            "PRAD",
            "Prostate",
            toil_dir=tmp_path,
            output_dir=destination,
        )


def test_symbol_map_stores_versioned_and_bare_ids(tmp_path):
    path = tmp_path / "probemap.tsv"
    path.write_text("id\tgene\nENSG0001.5\tGENEA\n")
    symbols = load_symbol_map(path)
    assert symbols.loc["ENSG0001.5"] == "GENEA"
    assert symbols.loc["ENSG0001"] == "GENEA"
