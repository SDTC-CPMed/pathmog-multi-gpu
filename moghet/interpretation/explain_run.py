#!/usr/bin/env python3
"""
Extract pathway/gene attention for a finished multi-fold run (e.g. exp004).

Rebuilds the per-fold clinical ColumnTransformer from split_info.json +
patient_clinical_features.csv (same recipe as fold_train / inference), because
.pt packages store raw clinical tensors that do not match clinical_in_features.

Paths are CLI arguments only (no cluster hardcoding). Deliver code via git
branch/PR, then on the cluster: ``git pull`` and run from ``moghet/``::

  python -m interpretation.explain_run \\
    --results-dir results/brca_exp004_brca_bs32_full200_g2 \\
    --data-dir data/processed/BRCA \\
    --output-dir results/explanations_exp004 \\
    --patients test --topk 20
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch_geometric.data import Batch
from tqdm import tqdm

# moghet/ on path when run as `python -m interpretation.explain_run` from moghet/
_MOGHET = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if _MOGHET not in sys.path:
    sys.path.insert(0, _MOGHET)

from interpretation.explain_module import HierarchicalGNNExplainer  # noqa: E402
from models.hierarchical_model import HierarchicalGNNModel  # noqa: E402


def hierarchical_collate_fn(data_packages):
    if not data_packages:
        return None
    list_of_graph_lists = [
        pkg["intra_pathway_graphs"]
        for pkg in data_packages
        if pkg.get("intra_pathway_graphs")
    ]
    if not list_of_graph_lists:
        return None
    clinical_features_list = [
        pkg["clinical_features"]
        for pkg in data_packages
        if pkg.get("intra_pathway_graphs")
    ]
    if not clinical_features_list:
        return None

    all_pathway_graphs = [g for sub in list_of_graph_lists for g in sub]
    pathway_to_patient_map = []
    patient_idx = 0
    for sub in list_of_graph_lists:
        pathway_to_patient_map.extend([patient_idx] * len(sub))
        patient_idx += 1

    graphs_batch = Batch.from_data_list(all_pathway_graphs)
    graphs_batch.pathway_to_patient_batch_map = torch.tensor(
        pathway_to_patient_map, dtype=torch.long
    )
    graphs_batch.pathway_idx = torch.tensor(
        [g.pathway_idx.item() for g in all_pathway_graphs], dtype=torch.long
    )
    gene_batch = []
    for i, g in enumerate(all_pathway_graphs):
        gene_batch.extend([i] * g["gene"].num_nodes)
    if not hasattr(graphs_batch, "batch") or not isinstance(graphs_batch.batch, dict):
        graphs_batch.batch = {}
    graphs_batch.batch["gene"] = torch.tensor(gene_batch, dtype=torch.long)

    return {
        "graphs_batch": graphs_batch,
        "clinical_features": torch.cat(clinical_features_list, dim=0),
    }


def list2tuple(obj):
    if isinstance(obj, list):
        return tuple(list2tuple(e) for e in obj)
    return obj


def fit_preprocessor(clinical_df: pd.DataFrame, train_ids: List[str]) -> ColumnTransformer:
    train_clinical = clinical_df.loc[train_ids]
    numeric = train_clinical.select_dtypes(include=np.number).columns.tolist()
    categorical = train_clinical.select_dtypes(include="object").columns.tolist()
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="passthrough",
    )
    pre.fit(train_clinical)
    return pre


def features_for_patients(pre, clinical_df: pd.DataFrame, patient_ids: List[str]) -> Dict[str, np.ndarray]:
    """Transform clinical rows for ``patient_ids``.

    An empty id list (``--max-patients 0`` or no overlap with the clinical
    index) must not be passed to ``ColumnTransformer.transform``.
    """
    if not patient_ids:
        return {}
    feats = pre.transform(clinical_df.loc[list(patient_ids)])
    return {pid: row for pid, row in zip(patient_ids, feats)}


def load_id_maps(data_dir: str):
    with open(osp.join(data_dir, "id_mappings.json")) as f:
        maps = json.load(f)
    pathway_idx_to_id = {v: k for k, v in maps.get("pathway_id_to_idx", {}).items()}
    gene_idx_to_id = {v: k for k, v in maps.get("gene_id_to_idx", {}).items()}

    pathway_names = {}
    info_path = osp.join(data_dir, "kegg_pathway_info.csv")
    if osp.exists(info_path):
        pdf = pd.read_csv(info_path)
        id_col = "pathway_id" if "pathway_id" in pdf.columns else "id"
        name_col = "name" if "name" in pdf.columns else pdf.columns[1]
        for _, row in pdf.iterrows():
            pid = str(row[id_col])
            if pid.lower() in {"id", "pathway_id"}:
                continue
            name = str(row[name_col])
            pathway_names[pid] = name.split(" - ")[0]

    structures = {}
    sp = osp.join(data_dir, "pathway_structures.json")
    if osp.exists(sp):
        with open(sp) as f:
            structures = json.load(f)

    return pathway_idx_to_id, gene_idx_to_id, pathway_names, structures


def get_fold_dirs(results_dir: str) -> List[str]:
    """Return fold directories that contain ``best_model.pt``.

    Do not stop at the first gap. A multi-GPU run can finish ``fold_3``
    before ``fold_2``; breaking on the first missing fold would drop the
    later completed folds from the average.
    """
    found = []
    for name in os.listdir(results_dir):
        if not name.startswith("fold_"):
            continue
        suffix = name.split("_", 1)[1]
        if not suffix.isdigit():
            continue
        fold_dir = osp.join(results_dir, name)
        if osp.exists(osp.join(fold_dir, "best_model.pt")):
            found.append((int(suffix), fold_dir))
        else:
            print(f"Warning: {name} has no best_model.pt; skipping")
    found.sort(key=lambda item: item[0])
    return [fold_dir for _, fold_dir in found]


def patient_ids_for_fold(
    split: dict, mode: str, clinical_index, max_patients: Optional[int]
) -> List[str]:
    if mode == "test":
        ids = list(split["test_patient_ids"])
    elif mode == "all":
        ids = sorted(set(clinical_index.tolist()))
    else:
        raise ValueError(mode)
    ids = [p for p in ids if p in clinical_index]
    if max_patients is not None:
        ids = ids[:max_patients]
    return ids


@torch.no_grad()
def explain_patients(
    model,
    explainer,
    graphs_dir: str,
    patient_ids: List[str],
    features_dict: Dict[str, np.ndarray],
    device: torch.device,
    num_pathways: int,
) -> Tuple[np.ndarray, List[dict]]:
    """Return (mean pathway attn [P], per-patient records)."""
    pathway_sum = np.zeros(num_pathways, dtype=np.float64)
    pathway_count = np.zeros(num_pathways, dtype=np.float64)
    records = []
    n_missing = 0
    n_empty = 0

    for pid in tqdm(patient_ids, desc="patients", leave=False):
        pt_path = osp.join(graphs_dir, f"{pid}.pt")
        if not osp.exists(pt_path):
            n_missing += 1
            continue
        pkg = torch.load(pt_path, map_location="cpu", weights_only=False)
        if not isinstance(pkg, dict) or "intra_pathway_graphs" not in pkg:
            n_empty += 1
            continue
        feat = features_dict[pid]
        pkg["clinical_features"] = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)

        batch = hierarchical_collate_fn([pkg])
        if batch is None:
            n_empty += 1
            continue
        graphs = batch["graphs_batch"].to(device)
        clinical = batch["clinical_features"].to(device)
        out = explainer.explain_full_forward(graphs, clinical)

        pathway_idx = graphs.pathway_idx.detach().cpu().numpy()
        attn = out["pathway_attention_weights"].squeeze(-1).detach().cpu().numpy()
        # attn shape [1, max_pathways] or [max_pathways]
        if attn.ndim == 2:
            attn = attn[0]
        attn = attn[: len(pathway_idx)]

        gene_attn = out["gene_attention_weights"].squeeze(-1).detach().cpu().numpy()
        gene_batch = graphs.batch["gene"].detach().cpu().numpy()

        top_genes = []
        for local_p, pidx in enumerate(pathway_idx):
            pathway_sum[pidx] += float(attn[local_p])
            pathway_count[pidx] += 1.0
            g_idx = np.where(gene_batch == local_p)[0]
            if gene_attn.ndim == 2:
                # [n_pathways_padded, max_genes]
                if local_p < gene_attn.shape[0] and len(g_idx) > 0:
                    local_vals = gene_attn[local_p, : len(g_idx)]
                else:
                    continue
            else:
                continue
            if local_vals.size == 0:
                continue
            best = int(np.argmax(local_vals))
            top_genes.append(
                {
                    "pathway_idx": int(pidx),
                    "gene_local_idx": best,
                    "attention": float(local_vals[best]),
                    "n_genes": int(local_vals.size),
                }
            )

        records.append(
            {
                "patient_id": pid,
                "risk_score": float(out["risk_score"].detach().cpu().squeeze()),
                "pathway_attention": {
                    int(p): float(a) for p, a in zip(pathway_idx, attn)
                },
                "top_gene_per_pathway": top_genes,
            }
        )

    if n_missing or n_empty:
        print(
            f"Warning: skipped patients missing_graphs={n_missing} empty_or_unreadable={n_empty}"
        )

    # Unseen pathways stay NaN so a fold that never observed them does not
    # pull the cross-fold mean toward 0.
    mean = np.full(num_pathways, np.nan, dtype=np.float64)
    np.divide(pathway_sum, pathway_count, out=mean, where=pathway_count > 0)
    return mean, records


def rank_gene_hits(gdf: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-pathway top-gene hits without small-pathway bias.

    Softmax attention is at least about ``1 / n_genes``, so sorting on raw
    mean attention ranks a one-off hit in a 2-gene pathway (attention >= 0.5)
    above a gene that is selected repeatedly in a large pathway. Rank by
    lift over that uniform baseline, weighted by how often the gene is hit.
    """
    grouped = gdf.groupby(["pathway_id", "pathway_name", "gene"], as_index=False).agg(
        mean_attention=("attention", "mean"),
        std_attention=("attention", "std"),
        n=("attention", "count"),
        n_genes=("n_genes", "max"),
    )
    uniform = 1.0 / grouped["n_genes"].clip(lower=1).astype(float)
    grouped["lift"] = grouped["mean_attention"] / uniform
    grouped["rank_score"] = grouped["lift"] * np.log1p(grouped["n"].astype(float))
    return grouped.sort_values(
        ["rank_score", "n", "mean_attention"], ascending=False
    ).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Explain a finished PathMoG CV run")
    parser.add_argument("--results-dir", required=True, help="Run dir with fold_*/best_model.pt")
    parser.add_argument("--data-dir", required=True, help="processed/<DATASET> directory")
    parser.add_argument("--output-dir", required=True, help="Where to write CSVs/JSON")
    parser.add_argument(
        "--patients",
        choices=["test", "all"],
        default="test",
        help="Which patients per fold (default: fold test set)",
    )
    parser.add_argument("--max-patients", type=int, default=None, help="Cap per fold (smoke)")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--save-per-patient",
        action="store_true",
        help="Also write per-fold patient JSON (large)",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    results_dir = osp.abspath(args.results_dir)
    data_dir = osp.abspath(args.data_dir)
    out_dir = osp.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    graphs_dir = osp.join(data_dir, "hierarchical_patient_data")
    clinical_path = osp.join(data_dir, "patient_clinical_features.csv")
    for p in [results_dir, graphs_dir, clinical_path]:
        if not osp.exists(p):
            raise FileNotFoundError(p)

    clinical_df = pd.read_csv(clinical_path, index_col=0)
    pathway_idx_to_id, gene_idx_to_id, pathway_names, structures = load_id_maps(data_dir)

    fold_dirs = get_fold_dirs(results_dir)
    if not fold_dirs:
        raise FileNotFoundError(f"No fold_*/best_model.pt under {results_dir}")

    print(f"Results: {results_dir}")
    print(f"Folds:   {len(fold_dirs)}")
    print(f"Data:    {data_dir}")
    print(f"Device:  {device}")
    print(f"Patients mode: {args.patients}")

    fold_pathway_means = []
    all_fold_summaries = []

    for fold_dir in fold_dirs:
        fold_name = osp.basename(fold_dir)
        print(f"\n=== {fold_name} ===")
        with open(osp.join(fold_dir, "model_params.json")) as f:
            params = json.load(f)
        with open(osp.join(fold_dir, "split_info.json")) as f:
            split = json.load(f)

        params["metadata"] = list2tuple(params["metadata"])
        num_pathways = int(params["num_pathways"])

        pre = fit_preprocessor(clinical_df, split["train_patient_ids"])
        patient_ids = patient_ids_for_fold(
            split, args.patients, clinical_df.index, args.max_patients
        )
        if not patient_ids:
            print(f"  no patients; skipping {fold_name}")
            all_fold_summaries.append(
                {"fold": fold_name, "n_patients": 0, "mean_risk": None}
            )
            continue
        features_dict = features_for_patients(pre, clinical_df, patient_ids)
        clinical_dim = int(next(iter(features_dict.values())).shape[0])
        print(f"  patients={len(patient_ids)} clinical_dim={clinical_dim}")

        model = HierarchicalGNNModel(
            metadata=params["metadata"],
            clinical_in_features=params["clinical_in_features"],
            num_pathways=params["num_pathways"],
            pathway_embedding_dim=params["pathway_embedding_dim"],
            gnn_hidden_channels=params["gnn_hidden_channels"],
            pathway_out_channels=params["pathway_out_channels"],
            intra_attention_hidden_channels=params["intra_attention_hidden_channels"],
            inter_attention_hidden_channels=params["inter_attention_hidden_channels"],
            clinical_hidden_channels=params["clinical_hidden_channels"],
            final_hidden_channels=params["final_hidden_channels"],
        )
        state = torch.load(
            osp.join(fold_dir, "best_model.pt"), map_location=device, weights_only=True
        )
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        explainer = HierarchicalGNNExplainer(
            model,
            idx_to_pathway_id=pathway_idx_to_id,
            idx_to_gene_id=gene_idx_to_id,
        )

        mean_path, records = explain_patients(
            model,
            explainer,
            graphs_dir,
            patient_ids,
            features_dict,
            device,
            num_pathways,
        )
        fold_pathway_means.append(mean_path)
        all_fold_summaries.append(
            {
                "fold": fold_name,
                "n_patients": len(records),
                "mean_risk": float(np.mean([r["risk_score"] for r in records]))
                if records
                else None,
            }
        )
        if args.save_per_patient:
            with open(osp.join(out_dir, f"{fold_name}_patients.json"), "w") as f:
                json.dump(records, f)

        # fold-level top genes (mean attention of per-pathway top gene — rough)
        gene_rows = []
        for rec in records:
            for g in rec["top_gene_per_pathway"]:
                pidx = g["pathway_idx"]
                pid = pathway_idx_to_id.get(pidx, f"pathway_{pidx}")
                genes = structures.get(pid, {}).get("genes", [])
                gname = (
                    genes[g["gene_local_idx"]]
                    if g["gene_local_idx"] < len(genes)
                    else f"local_{g['gene_local_idx']}"
                )
                gene_rows.append(
                    {
                        "fold": fold_name,
                        "patient_id": rec["patient_id"],
                        "pathway_id": pid,
                        "pathway_name": pathway_names.get(pid, pid),
                        "gene": gname,
                        "attention": g["attention"],
                        "n_genes": g.get("n_genes", 1),
                    }
                )
        if gene_rows:
            pd.DataFrame(gene_rows).to_csv(
                osp.join(out_dir, f"{fold_name}_top_gene_per_pathway.csv"), index=False
            )

        del model, explainer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pathway_csv = osp.join(out_dir, "pathway_importance_fold_mean.csv")
    if not fold_pathway_means:
        pd.DataFrame(
            columns=[
                "pathway_idx",
                "pathway_id",
                "pathway_name",
                "mean_attention",
                "std_attention",
                "n_folds",
            ]
        ).to_csv(pathway_csv, index=False)
        summary = {
            "results_dir": results_dir,
            "data_dir": data_dir,
            "patients_mode": args.patients,
            "max_patients": args.max_patients,
            "folds": all_fold_summaries,
            "top_pathways": [],
        }
        with open(osp.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("No patients explained; wrote empty outputs")
        print(f"Done. Output dir: {out_dir}")
        return

    stacked = np.stack(fold_pathway_means, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_pathway = np.nanmean(stacked, axis=0)
        std_pathway = np.nanstd(stacked, axis=0)

    rows = []
    for idx, (m, s) in enumerate(zip(mean_pathway, std_pathway)):
        pid = pathway_idx_to_id.get(idx, f"pathway_{idx}")
        observed = int(np.sum(np.isfinite(stacked[:, idx])))
        rows.append(
            {
                "pathway_idx": idx,
                "pathway_id": pid,
                "pathway_name": pathway_names.get(pid, pid),
                "mean_attention": float(m),
                "std_attention": float(s),
                "n_folds": observed,
            }
        )
    pathway_df = pd.DataFrame(rows).sort_values("mean_attention", ascending=False)
    pathway_df.to_csv(pathway_csv, index=False)

    topk = pathway_df.dropna(subset=["mean_attention"]).head(args.topk)
    print(f"\n=== Top {args.topk} pathways (mean attention over folds) ===")
    for i, r in enumerate(topk.itertuples(index=False), 1):
        print(
            f"{i:2d}. {r.pathway_name} ({r.pathway_id}): "
            f"{r.mean_attention:.4f} ± {r.std_attention:.4f}"
        )

    summary = {
        "results_dir": results_dir,
        "data_dir": data_dir,
        "patients_mode": args.patients,
        "max_patients": args.max_patients,
        "folds": all_fold_summaries,
        "top_pathways": topk.to_dict(orient="records"),
    }
    with open(osp.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Aggregate gene CSVs if present
    gene_parts = [
        osp.join(out_dir, f"{osp.basename(d)}_top_gene_per_pathway.csv") for d in fold_dirs
    ]
    gene_parts = [p for p in gene_parts if osp.exists(p)]
    if gene_parts:
        gdf = pd.concat([pd.read_csv(p) for p in gene_parts], ignore_index=True)
        if "n_genes" not in gdf.columns:
            gdf["n_genes"] = 1
        gene_agg = rank_gene_hits(gdf)
        gene_agg.to_csv(osp.join(out_dir, "gene_importance_aggregated.csv"), index=False)
        print(f"\n=== Top {args.topk} genes (aggregated top-per-pathway hits) ===")
        for i, r in enumerate(gene_agg.head(args.topk).itertuples(index=False), 1):
            print(
                f"{i:2d}. {r.gene} in {r.pathway_name} ({r.pathway_id}): "
                f"{r.mean_attention:.4f} lift={r.lift:.2f} (n={int(r.n)})"
            )

    print(f"\nWrote: {pathway_csv}")
    print(f"Wrote: {osp.join(out_dir, 'summary.json')}")
    print(f"Done. Output dir: {out_dir}")


if __name__ == "__main__":
    main()
