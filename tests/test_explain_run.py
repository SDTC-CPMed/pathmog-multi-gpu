"""CPU tests for explain_run id maps, empty inputs, and gene ranking."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from interpretation.explain_module import HierarchicalGNNExplainer  # noqa: E402
from interpretation.explain_run import (  # noqa: E402
    explain_patients,
    features_for_patients,
    fit_preprocessor,
    get_fold_dirs,
    hierarchical_collate_fn,
    patient_ids_for_fold,
    rank_gene_hits,
)
from models.hierarchical_model import HierarchicalGNNModel  # noqa: E402


def _pathway_graph(n_genes: int, pathway_idx: int) -> HeteroData:
    graph = HeteroData()
    graph["gene"].x = torch.randn(n_genes, 3)
    src = torch.arange(0, n_genes - 1)
    dst = src + 1
    graph["gene", "to", "gene"].edge_index = torch.stack([src, dst], dim=0)
    graph.pathway_idx = torch.tensor(pathway_idx)
    return graph


def _tiny_model() -> HierarchicalGNNModel:
    sample = _pathway_graph(3, 0)
    return HierarchicalGNNModel(
        metadata=sample.metadata(),
        clinical_in_features=3,
        num_pathways=4,
        pathway_embedding_dim=8,
        gnn_hidden_channels=16,
        pathway_out_channels=8,
        intra_attention_hidden_channels=4,
        inter_attention_hidden_channels=4,
        clinical_hidden_channels=8,
        final_hidden_channels=8,
    )


def _one_patient_batch():
    package = {
        "intra_pathway_graphs": [_pathway_graph(3, 0), _pathway_graph(4, 1)],
        "clinical_features": torch.zeros(1, 3),
    }
    batch = hierarchical_collate_fn([package])
    assert batch is not None
    return batch


def test_explainer_without_id_maps_does_not_crash():
    """HierarchicalGNNExplainer(model) used to miss idx_to_pathway_id."""
    model = _tiny_model()
    explainer = HierarchicalGNNExplainer(model)
    assert explainer.idx_to_pathway_id == {}
    assert explainer.idx_to_gene_id == {}
    assert explainer.idx_to_patient_id == {}

    batch = _one_patient_batch()
    out = explainer.explain_full_forward(
        batch["graphs_batch"], batch["clinical_features"]
    )
    assert out["risk_score"].shape[0] == 1
    assert len(out["pathway_names"]) == 2
    assert out["pathway_names"][0].startswith("通路")


def test_explainer_uses_passed_pathway_ids():
    model = _tiny_model()
    explainer = HierarchicalGNNExplainer(
        model, idx_to_pathway_id={2: "hsa04064", 0: "hsa00010"}
    )
    package = {
        "intra_pathway_graphs": [_pathway_graph(3, 2), _pathway_graph(4, 0)],
        "clinical_features": torch.zeros(1, 3),
    }
    batch = hierarchical_collate_fn([package])
    out = explainer.explain_full_forward(
        batch["graphs_batch"], batch["clinical_features"]
    )
    assert out["pathway_names"] == ["hsa04064", "hsa00010"]


def test_get_fold_dirs_keeps_later_folds_when_one_is_missing(tmp_path):
    for name in ("fold_1", "fold_3"):
        fold = tmp_path / name
        fold.mkdir()
        (fold / "best_model.pt").write_bytes(b"pt")
    (tmp_path / "fold_2").mkdir()
    (tmp_path / "not_a_fold").mkdir()
    found = [Path(path).name for path in get_fold_dirs(str(tmp_path))]
    assert found == ["fold_1", "fold_3"]


def test_features_for_patients_empty_list():
    frame = pd.DataFrame({"age": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
    pre = fit_preprocessor(frame, ["a", "b"])
    assert features_for_patients(pre, frame, []) == {}
    transformed = features_for_patients(pre, frame, ["c"])
    assert set(transformed) == {"c"}
    ids = patient_ids_for_fold(
        {"test_patient_ids": ["a", "b", "missing"]},
        "test",
        frame.index,
        0,
    )
    assert ids == []


def test_explain_patients_empty_uses_nan_not_zero():
    mean, records = explain_patients(
        None, None, "unused", [], {}, torch.device("cpu"), 4
    )
    assert records == []
    assert mean.shape == (4,)
    assert np.isnan(mean).all()


def test_rank_gene_hits_prefers_repeated_large_pathway_hit():
    rows = [{"pathway_id": "small", "pathway_name": "Small", "gene": "ONCE", "attention": 0.6, "n_genes": 2}]
    rows.extend(
        {
            "pathway_id": "large",
            "pathway_name": "Large",
            "gene": "OFTEN",
            "attention": 0.08,
            "n_genes": 50,
        }
        for _ in range(8)
    )
    ranked = rank_gene_hits(pd.DataFrame(rows))
    assert ranked.iloc[0]["gene"] == "OFTEN"
    by_raw = ranked.sort_values("mean_attention", ascending=False)
    assert by_raw.iloc[0]["gene"] == "ONCE"
