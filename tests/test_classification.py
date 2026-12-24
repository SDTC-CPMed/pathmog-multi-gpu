"""CPU tests for sample ids, classification config, BCE, and grouped splits."""

from __future__ import annotations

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

from core.data_loader import ClassificationDataset, hierarchical_collate_fn  # noqa: E402
from data_processing.prepare_classification import (  # noqa: E402
    patient_id_from_sample,
    prepare_classification,
    standardize_sample_id,
    zero_modalities_without_both_classes,
)
from models.hierarchical_model import HierarchicalGNNModel  # noqa: E402
from training.engine import evaluate, train_one_epoch  # noqa: E402
from training.fold_train import build_config, limit_smoke_classification_labels  # noqa: E402
from training.loss import bce_logits_loss  # noqa: E402
from training.metrics import classification_scores  # noqa: E402
from training.splits import grouped_train_test_split, prepare_grouped_cv_splits  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def test_sample_id_keeps_tumor_and_normal_and_shares_donor():
    tumor = standardize_sample_id("TCGA-XX-XXXX-01A-11R-A123-07")
    normal = standardize_sample_id("TCGA-XX-XXXX-11A-02R-A123-13")
    assert tumor == "TCGA-XX-XXXX-01"
    assert normal == "TCGA-XX-XXXX-11"
    assert tumor != normal

    short_tumor = standardize_sample_id("TCGA-XX-XXXX-01")
    short_normal = standardize_sample_id("TCGA-XX-XXXX-11")
    assert short_tumor == "TCGA-XX-XXXX-01"
    assert short_normal == "TCGA-XX-XXXX-11"

    donor_tumor = patient_id_from_sample(tumor)
    donor_normal = patient_id_from_sample(normal)
    assert donor_tumor == "TCGA-XX-XXXX"
    assert donor_normal == "TCGA-XX-XXXX"
    assert donor_tumor == donor_normal
    assert len(donor_tumor) == 12
    assert len(patient_id_from_sample("TCGA-XX-XXXX-01")) == 12
    assert len(patient_id_from_sample("TCGA-XX-XXXX-11")) == 12
    assert patient_id_from_sample(float("nan")) == ""
    assert patient_id_from_sample("nan") == ""
    assert standardize_sample_id("TCGA_XX-XXXX-01A") == "TCGA-XX-XXXX-01"
    assert patient_id_from_sample("TCGA_XX-XXXX-01A") == "TCGA-XX-XXXX"
    assert patient_id_from_sample("TCGA_XX-XXXX-11") == patient_id_from_sample("TCGA-XX-XXXX-01")


def test_build_config_classification_and_unknown_task(tmp_path):
    cfg = build_config(
        str(tmp_path),
        "BRCA",
        task="classification",
        num_pathways=2,
        output_suffix="unit",
    )
    assert cfg["task"] == "classification"
    assert cfg["loss"] == "bce_with_logits"
    assert cfg["model_params"]["task"] == "classification"
    assert cfg["model_params"]["gnn_hidden_channels"] == 64
    assert cfg["clinical_in_features"] == 1
    assert cfg["sample_labels_path"].endswith("BRCA_cls/sample_labels.csv")
    assert "survival_data_path" not in cfg
    assert cfg["output_dir"].endswith("brca_unit_cls")

    survival = build_config(
        str(tmp_path),
        "BRCA",
        num_pathways=2,
        output_suffix="unit",
    )
    assert survival["task"] == "survival"
    assert survival["loss"] == "cox"
    assert survival["model_params"]["task"] == "survival"
    assert "sample_labels_path" not in survival

    with pytest.raises(ValueError, match="Unknown task"):
        build_config(str(tmp_path), "BRCA", task="regression", num_pathways=2)


def test_classification_head_bce_is_finite_on_cpu():
    torch.manual_seed(0)
    metadata = (["gene"], [("gene", "to", "gene")])
    model = HierarchicalGNNModel(
        gnn_hidden_channels=4,
        pathway_out_channels=4,
        metadata=metadata,
        num_pathways=2,
        pathway_embedding_dim=4,
        intra_attention_hidden_channels=4,
        inter_attention_hidden_channels=4,
        clinical_in_features=1,
        clinical_hidden_channels=4,
        final_hidden_channels=4,
        dropout_rate=0.0,
        task="classification",
    )
    model.train()
    assert model.task == "classification"
    assert hasattr(model, "classification_head")
    assert not hasattr(model, "survival_head")

    fusion = torch.randn(5, 4 + 4)
    logits = model.classification_head(fusion)
    assert logits.shape == (5, 1)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    loss = bce_logits_loss(logits, labels, pos_weight=2.0)
    assert loss.shape == torch.Size([])
    assert bool(torch.isfinite(loss))
    loss.backward()
    weight_grad = model.classification_head[0].weight.grad
    assert weight_grad is not None
    assert bool(torch.isfinite(weight_grad).all())


def _paired_samples(n_donors: int):
    sample_ids = []
    patient_ids = []
    for index in range(n_donors):
        donor = f"TCGA-A1-{index:04d}"
        sample_ids.append(f"{donor}-01")
        patient_ids.append(donor)
        sample_ids.append(f"{donor}-11")
        patient_ids.append(donor)
    return sample_ids, patient_ids


def _groups_of(sample_ids, patient_ids, selected):
    donor_of = {sample_id: donor for sample_id, donor in zip(sample_ids, patient_ids)}
    return {donor_of[str(sample_id)] for sample_id in selected}


def _labels_for(sample_ids):
    return [1.0 if str(sample_id).endswith("-01") else 0.0 for sample_id in sample_ids]


def _class_set(sample_ids, selected):
    label_of = {
        sample_id: label for sample_id, label in zip(sample_ids, _labels_for(sample_ids))
    }
    return {int(label_of[str(sample_id)]) for sample_id in selected}


def test_grouped_splits_keep_each_donor_on_one_side():
    sample_ids, patient_ids = _paired_samples(12)
    labels = _labels_for(sample_ids)
    train_ids, test_ids = grouped_train_test_split(
        sample_ids,
        patient_ids,
        labels,
        test_size=0.25,
        random_state=0,
    )
    assert _class_set(sample_ids, train_ids) == {0, 1}
    assert _class_set(sample_ids, test_ids) == {0, 1}
    train_donors = _groups_of(sample_ids, patient_ids, train_ids)
    test_donors = _groups_of(sample_ids, patient_ids, test_ids)
    assert train_donors.isdisjoint(test_donors)
    assert train_donors
    assert test_donors

    _, folds = prepare_grouped_cv_splits(
        sample_ids,
        patient_ids,
        labels,
        n_splits=3,
        test_size=0.2,
        random_state=0,
    )
    assert len(folds) == 3
    for fold in folds:
        train_groups = _groups_of(sample_ids, patient_ids, fold["train_patient_ids"])
        val_groups = _groups_of(sample_ids, patient_ids, fold["val_patient_ids"])
        test_groups = _groups_of(sample_ids, patient_ids, fold["test_patient_ids"])
        assert train_groups.isdisjoint(val_groups)
        assert train_groups.isdisjoint(test_groups)
        assert val_groups.isdisjoint(test_groups)
        for donor in train_groups | val_groups | test_groups:
            tumor = f"{donor}-01"
            normal = f"{donor}-11"
            sides = []
            if tumor in fold["train_patient_ids"] or normal in fold["train_patient_ids"]:
                sides.append("train")
            if tumor in fold["val_patient_ids"] or normal in fold["val_patient_ids"]:
                sides.append("val")
            if tumor in fold["test_patient_ids"] or normal in fold["test_patient_ids"]:
                sides.append("test")
            assert sides == [sides[0]]
        assert _class_set(sample_ids, fold["train_patient_ids"]) == {0, 1}
        assert _class_set(sample_ids, fold["val_patient_ids"]) == {0, 1}
        assert _class_set(sample_ids, fold["test_patient_ids"]) == {0, 1}


def test_smoke_subset_keeps_both_classes_when_tumors_sort_first():
    rows = []
    for index in range(20):
        donor = f"TCGA-AA-{index:04d}"
        rows.append(
            {
                "sample_id": f"{donor}-01",
                "patient_id": donor,
                "label": 1.0,
                "sample_type": "Primary Tumor",
            }
        )
    for index in range(3):
        donor = f"TCGA-ZZ-{index:04d}"
        rows.append(
            {
                "sample_id": f"{donor}-01",
                "patient_id": donor,
                "label": 1.0,
                "sample_type": "Primary Tumor",
            }
        )
        rows.append(
            {
                "sample_id": f"{donor}-11",
                "patient_id": donor,
                "label": 0.0,
                "sample_type": "Solid Tissue Normal",
            }
        )
    frame = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
    assert set(frame.iloc[:10]["label"].astype(int)) == {1}
    limited = limit_smoke_classification_labels(frame, max_samples=10)
    assert set(limited["label"].astype(int)) == {0, 1}
    donors = set(limited["patient_id"])
    for donor in donors:
        donor_rows = frame[frame["patient_id"] == donor]
        kept = limited[limited["patient_id"] == donor]
        assert len(kept) == len(donor_rows)


def test_collate_skips_none_packages():
    assert hierarchical_collate_fn([None, {"label": 0.0, "intra_pathway_graphs": []}]) is None


def test_cnv_mutation_kept_only_when_both_classes_are_measured():
    labels = pd.DataFrame(
        {"sample_id": ["TCGA-AA-0001-01", "TCGA-AA-0001-11"], "label": [1, 0]}
    )
    covered = pd.DataFrame(
        [[2.0, 0.0], [-1.0, 1.0]],
        index=labels["sample_id"],
        columns=["GENEA", "GENEB"],
    )
    missing_normals = pd.DataFrame(
        [[1.0, 1.0], [np.nan, np.nan]],
        index=labels["sample_id"],
        columns=["GENEA", "GENEB"],
    )
    kept_cnv, zero_mutation = zero_modalities_without_both_classes(
        labels, covered, missing_normals
    )
    assert kept_cnv.loc["TCGA-AA-0001-01", "GENEA"] == 2.0
    assert kept_cnv.loc["TCGA-AA-0001-11", "GENEB"] == 1.0
    assert np.count_nonzero(zero_mutation.to_numpy()) == 0


def _write_tsv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, sep="\t")


def _synthetic_cohort(raw_dir: Path) -> None:
    samples = [
        "TCGA-AA-0001-01A",
        "TCGA-AA-0001-11A",
        "TCGA-AA-0002-01A",
        "TCGA-AA-0002-11A",
    ]
    genes = ["GENEA", "GENEB", "GENEC"]
    clinical = pd.DataFrame(
        {
            "sample_type": [
                "Primary Tumor",
                "Solid Tissue Normal",
                "Primary Tumor",
                "Solid Tissue Normal",
            ]
        },
        index=samples,
    )
    clinical.index.name = "sample"
    expression = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5], [0.2, 0.4, 0.6, 0.8]],
        index=genes,
        columns=samples,
    )
    expression.index.name = "sample"
    tumor_only = ["TCGA-AA-0001-01A", "TCGA-AA-0002-01A"]
    cnv = pd.DataFrame(
        [[2.0, -1.0], [1.0, 2.0], [-2.0, 1.0]],
        index=genes,
        columns=tumor_only,
    )
    cnv.index.name = "sample"
    mutation = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        index=genes,
        columns=tumor_only,
    )
    mutation.index.name = "sample"
    _write_tsv(raw_dir / "TCGA.ZZ.sampleMap_ZZ_clinicalMatrix", clinical)
    _write_tsv(raw_dir / "HiSeqV2", expression)
    _write_tsv(raw_dir / "Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes", cnv)
    _write_tsv(raw_dir / "ZZ_mc3_gene_level.txt", mutation)

    kegg = raw_dir / "kegg_data"
    kegg.mkdir()
    (kegg / "human_pathways.txt").write_text("hsa00010\tGlycolysis\n")
    (kegg / "hsa00010_genes.txt").write_text(
        "entrez_id\tgene_symbol\n1\tGENEA\n2\tGENEB\n3\tGENEC\n"
    )
    (kegg / "hsa00010.xml").write_text(
        """<?xml version="1.0"?>
<pathway name="path:hsa00010" org="hsa" number="00010">
  <entry id="1" name="hsa:1" type="gene"><graphics name="GENEA"/></entry>
  <entry id="2" name="hsa:2" type="gene"><graphics name="GENEB"/></entry>
  <relation entry1="1" entry2="2" type="PPrel"><subtype name="activation"/></relation>
</pathway>
"""
    )


def test_prepare_classification_trains_on_cpu_without_assay_leakage(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    project = tmp_path / "proj"
    output_dir = project / "data" / "processed" / "ZZ_cls"
    _synthetic_cohort(raw_dir)
    prepare_classification("ZZ", raw_dir=raw_dir, output_dir=output_dir)

    mappings = json.loads((output_dir / "id_mappings.json").read_text())
    for key in (
        "sample_id_to_idx",
        "patient_id_to_idx",
        "gene_id_to_idx",
        "pathway_id_to_idx",
    ):
        assert mappings[key]
    assert (output_dir / "pathway_structures.json").is_file()
    assert set(mappings["patient_id_to_idx"]) == {"TCGA-AA-0001", "TCGA-AA-0002"}
    assert "TCGA-AA-0001-01" in mappings["sample_id_to_idx"]
    assert "TCGA-AA-0001-11" in mappings["sample_id_to_idx"]

    graph_dir = output_dir / "hierarchical_patient_data"
    for sample_id in ("TCGA-AA-0001-01", "TCGA-AA-0001-11"):
        package = torch.load(graph_dir / f"{sample_id}.pt", weights_only=False)
        features = package["intra_pathway_graphs"][0]["gene"].x
        assert features.shape[1] == 3
        assert torch.count_nonzero(features[:, 1]) == 0
        assert torch.count_nonzero(features[:, 2]) == 0
        assert torch.count_nonzero(features[:, 0]) > 0
        assert package["clinical_features"].shape == (1, 1)
        assert float(package["clinical_features"].abs().sum()) == 0.0

    cfg = build_config(str(project), "ZZ", task="classification", output_suffix="unit")
    assert cfg["task"] == "classification"
    assert cfg["model_params"]["num_pathways"] == len(mappings["pathway_id_to_idx"])
    assert cfg["amp"] == "off"

    labels = pd.read_csv(output_dir / "sample_labels.csv")
    dataset = ClassificationDataset(
        cfg["data_path"],
        labels["sample_id"].tolist(),
        dict(zip(labels["sample_id"], labels["label"])),
        dict(zip(labels["sample_id"], labels["patient_id"])),
    )
    loader = DataLoader(
        dataset, batch_size=2, shuffle=False, collate_fn=hierarchical_collate_fn
    )
    first = next(iter(loader))
    assert first is not None
    assert "label" in first
    assert "time" not in first

    metadata = first["graphs_batch"].metadata()
    params = dict(cfg["model_params"])
    params.update(
        {
            "gnn_hidden_channels": 4,
            "pathway_out_channels": 4,
            "intra_attention_hidden_channels": 4,
            "inter_attention_hidden_channels": 4,
            "clinical_hidden_channels": 4,
            "final_hidden_channels": 4,
            "pathway_embedding_dim": 4,
            "dropout_rate": 0.0,
        }
    )
    torch.manual_seed(0)
    model = HierarchicalGNNModel(
        metadata=metadata,
        clinical_in_features=1,
        **params,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss = train_one_epoch(
        model,
        loader,
        optimizer,
        torch.device("cpu"),
        accumulation_steps=2,
        verbosity=0,
        amp="off",
        task="classification",
        pos_weight=1.0,
    )
    assert np.isfinite(loss)
    results = evaluate(
        model,
        loader,
        torch.device("cpu"),
        return_predictions=True,
        verbosity=0,
        amp="off",
        task="classification",
    )
    scored = classification_scores(
        results["predictions"]["labels"],
        results["predictions"]["probabilities"],
    )
    assert results["auroc"] == pytest.approx(scored["auroc"])
    assert np.isfinite(results["auroc"])
    assert "c_index" not in results
