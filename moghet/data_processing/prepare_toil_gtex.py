#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Build tumor-versus-GTEx classification graphs from the UCSC Toil recompute.

The healthy class is GTEx tissue from people without cancer, not TCGA
adjacent normal. Label 1 is a TCGA primary tumor. Label 0 is GTEx normal
tissue of the same primary site. TCGA solid-tissue normals and metastatic
samples are left out.

Expression is ``TcgaTargetGtex_rsem_gene_tpm``: log2(TPM + 0.001), genes by
Ensembl id. Those ids are mapped to the Hugo symbols used by the KEGG
graphs. CNV and mutation are not in Toil, so those channels are zero.
Clinical fields are not used.

Expected files in ``--toil-dir`` (default ``moghet/data/raw/<DATASET>_toil``):

- ``TcgaTargetGTEX_phenotype.txt.gz``
- ``gencode.v23.annotation.gene.probemap``
- ``TcgaTargetGtex_rsem_gene_tpm.gz``

Run from ``moghet/``::

    python -m data_processing.prepare_toil_gtex --dataset PRAD --primary-site Prostate
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from data_processing.prepare_classification import (
    _align_matrix,
    _relation_frames,
    load_kegg_annotations,
    moghet_dir,
    precompute_pathway_structures,
    project_root,
    resolve_kegg_dir,
    standardize_sample_id,
    write_id_mappings,
    write_outputs,
    write_sample_graphs,
)

logger = logging.getLogger(__name__)

PHENOTYPE_NAME = "TcgaTargetGTEX_phenotype.txt.gz"
PROBEMAP_NAME = "gencode.v23.annotation.gene.probemap"
EXPRESSION_NAME = "TcgaTargetGtex_rsem_gene_tpm.gz"

TUMOR_SAMPLE_TYPE = "Primary Tumor"
NORMAL_SAMPLE_TYPE = "Normal Tissue"
TCGA_STUDY = "TCGA"
GTEX_STUDY = "GTEX"


def default_toil_dir(dataset: str) -> Path:
    """Return ``moghet/data/raw/<DATASET>_toil``."""
    return moghet_dir() / "data" / "raw" / f"{dataset.strip().upper()}_toil"


def default_output_dir(dataset: str) -> Path:
    """Return ``moghet/data/processed/<DATASET>_gtex_cls``."""
    return project_root() / "moghet" / "data" / "processed" / f"{dataset.strip().upper()}_gtex_cls"


def toil_donor_id(sample_id: object) -> str:
    """Return the person id used to keep a donor on one side of a split.

    TCGA uses the first three barcode tokens. GTEx uses ``GTEX-<donor>``.
    Other ids are returned unchanged after the TCGA sample-id cleanup.

    Parameters
    ----------
    sample_id : object
        Toil sample id, for example ``TCGA-EJ-7312-01`` or ``GTEX-1117F-0226-SM-5GZWT``.

    Returns
    -------
    str
        Donor id, or ``""`` when ``sample_id`` is missing.
    """
    text = standardize_sample_id(sample_id)
    if not text:
        return ""
    parts = text.split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    if len(parts) >= 2 and parts[0] == "GTEX":
        return "-".join(parts[:2])
    return text


def load_toil_phenotype(path: Path) -> pd.DataFrame:
    """Load the Toil phenotype table with ``sample`` as the row index."""
    frame = pd.read_csv(path, sep="\t", dtype=str, encoding="latin1")
    if "sample" not in frame.columns:
        raise ValueError(f"{path} has no sample column. Columns: {list(frame.columns)}")
    frame = frame.set_index("sample", drop=False)
    frame.index = frame.index.astype(str)
    return frame


def select_toil_labels(phenotype: pd.DataFrame, primary_site: str) -> pd.DataFrame:
    """Keep TCGA primary tumors and GTEx normals for one primary site.

    Parameters
    ----------
    phenotype : pandas.DataFrame
        Toil phenotype with ``_primary_site``, ``_sample_type``, and ``_study``.
    primary_site : str
        Value of ``_primary_site``, matched without regard to case.

    Returns
    -------
    pandas.DataFrame
        Columns ``sample_id``, ``patient_id``, ``label``, ``sample_type``.
        Label 1 is primary tumor. Label 0 is GTEx normal tissue.
    """
    required = ["_primary_site", "_sample_type", "_study"]
    missing = [column for column in required if column not in phenotype.columns]
    if missing:
        raise ValueError(f"Phenotype is missing {missing}.")
    site = phenotype["_primary_site"].fillna("").str.casefold()
    wanted = site == primary_site.strip().casefold()
    study = phenotype.loc[wanted, "_study"].fillna("")
    sample_type = phenotype.loc[wanted, "_sample_type"].fillna("")
    tumor = (study == TCGA_STUDY) & (sample_type == TUMOR_SAMPLE_TYPE)
    normal = (study == GTEX_STUDY) & (sample_type == NORMAL_SAMPLE_TYPE)
    chosen = phenotype.loc[wanted].loc[tumor | normal].copy()
    if chosen.empty:
        raise ValueError(
            f"No TCGA primary tumors or GTEx normals for primary site {primary_site!r}."
        )
    labels = pd.DataFrame(
        {
            "sample_id": [standardize_sample_id(sample_id) for sample_id in chosen.index],
            "patient_id": [toil_donor_id(sample_id) for sample_id in chosen.index],
            "label": np.where(chosen["_sample_type"].to_numpy() == TUMOR_SAMPLE_TYPE, 1, 0),
            "sample_type": chosen["_sample_type"].to_numpy(),
        }
    )
    labels = labels[(labels["sample_id"] != "") & (labels["patient_id"] != "")]
    labels = labels.drop_duplicates("sample_id").sort_values("sample_id").reset_index(drop=True)
    if set(labels["label"].tolist()) != {0, 1}:
        raise ValueError(
            "Toil selection must contain both GTEx normals and TCGA primary tumors. "
            f"Found labels {sorted(set(labels['label'].tolist()))}."
        )
    return labels


def load_symbol_map(probemap_path: Path) -> pd.Series:
    """Map a versioned or bare Ensembl gene id to a Hugo symbol.

    The version suffix after the dot is stored as well as the bare id, so
    either form in the expression matrix matches.
    """
    probe = pd.read_csv(probemap_path, sep="\t", dtype=str, usecols=["id", "gene"])
    probe = probe.dropna(subset=["id", "gene"])
    probe["id"] = probe["id"].str.strip()
    probe["gene"] = probe["gene"].str.strip()
    probe = probe[(probe["id"] != "") & (probe["gene"] != "")]
    bare = probe.copy()
    bare["id"] = bare["id"].str.split(".").str[0]
    combined = pd.concat([probe, bare], ignore_index=True)
    combined = combined.drop_duplicates("id", keep="first")
    return pd.Series(combined["gene"].to_numpy(), index=combined["id"].to_numpy())


def collapse_to_symbols(expression: pd.DataFrame, symbol_by_ensembl: pd.Series) -> pd.DataFrame:
    """Return samples by Hugo symbol, one row per symbol.

    Parameters
    ----------
    expression : pandas.DataFrame
        Index is Ensembl gene id. Columns are sample ids. Values are
        log2(TPM + 0.001).
    symbol_by_ensembl : pandas.Series
        Ensembl id to Hugo symbol.

    Returns
    -------
    pandas.DataFrame
        Index is sample id. Columns are Hugo symbols. When several Ensembl
        ids share a symbol, the id with the highest mean expression is kept.
    """
    symbols = symbol_by_ensembl.reindex(expression.index.astype(str))
    kept = expression.loc[symbols.notna()].copy()
    kept["_symbol"] = symbols.loc[symbols.notna()].to_numpy()
    means = kept.drop(columns="_symbol").mean(axis=1, skipna=True)
    order = means.sort_values(ascending=False).index
    kept = kept.loc[order]
    kept = kept.drop_duplicates("_symbol", keep="first")
    collapsed = kept.drop(columns="_symbol").T
    collapsed.columns = kept["_symbol"].to_numpy()
    collapsed.index.name = "sample_id"
    collapsed = collapsed.loc[:, ~collapsed.columns.duplicated(keep="first")]
    return collapsed.apply(pd.to_numeric, errors="coerce")


def read_toil_expression(path: Path, sample_ids: Iterable[str]) -> pd.DataFrame:
    """Read selected samples from the genes-by-samples Toil TPM matrix.

    Parameters
    ----------
    path : pathlib.Path
        Gzipped ``TcgaTargetGtex_rsem_gene_tpm`` table.
    sample_ids : iterable of str
        Sample ids to keep. Ids absent from the matrix are omitted.

    Returns
    -------
    pandas.DataFrame
        Index is Ensembl gene id. Columns are the requested sample ids that
        were present.
    """
    wanted = [str(sample_id) for sample_id in sample_ids]
    header = pd.read_csv(path, sep="\t", nrows=0)
    gene_column = header.columns[0]
    present = [sample_id for sample_id in wanted if sample_id in header.columns]
    missing = len(wanted) - len(present)
    if not present:
        raise ValueError(f"None of the {len(wanted)} sample ids are columns of {path}.")
    if missing:
        logger.warning("%d selected samples are absent from %s.", missing, path.name)
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=[gene_column, *present],
        index_col=0,
        dtype={gene_column: str},
    )
    frame.index = frame.index.astype(str)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame.loc[:, present]


def prepare_toil_gtex(
    dataset: str,
    primary_site: str,
    toil_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    kegg_dir: Optional[Path] = None,
) -> Path:
    """Write GTEx-versus-tumor graphs for one Toil primary site.

    Parameters
    ----------
    dataset : str
        Cohort code used in the output directory name, for example ``PRAD``.
    primary_site : str
        ``_primary_site`` value in the Toil phenotype, for example ``Prostate``.
    toil_dir : pathlib.Path, optional
        Directory with the phenotype, probe map, and TPM matrix.
    output_dir : pathlib.Path, optional
        Defaults to ``moghet/data/processed/<DATASET>_gtex_cls``.
    kegg_dir : pathlib.Path, optional
        KEGG directory. Defaults to the directory used by classification prep.

    Returns
    -------
    pathlib.Path
        The output directory.
    """
    dataset = dataset.strip().upper()
    source = Path(toil_dir) if toil_dir is not None else default_toil_dir(dataset)
    destination = Path(output_dir) if output_dir is not None else default_output_dir(dataset)
    phenotype_path = source / PHENOTYPE_NAME
    probemap_path = source / PROBEMAP_NAME
    expression_path = source / EXPRESSION_NAME
    for path in (phenotype_path, probemap_path, expression_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Toil file: {path}")

    phenotype = load_toil_phenotype(phenotype_path)
    labels = select_toil_labels(phenotype, primary_site)
    logger.info(
        "Selected %d TCGA primary tumors and %d GTEx normals at %s.",
        int((labels["label"] == 1).sum()),
        int((labels["label"] == 0).sum()),
        primary_site,
    )
    expression = read_toil_expression(expression_path, labels["sample_id"])
    symbols = load_symbol_map(probemap_path)
    by_symbol = collapse_to_symbols(expression, symbols)
    labels = labels[labels["sample_id"].isin(by_symbol.index)].reset_index(drop=True)
    if set(labels["label"].tolist()) != {0, 1}:
        raise ValueError("Expression subset lost a class.")

    kegg = load_kegg_annotations(Path(kegg_dir) if kegg_dir is not None else resolve_kegg_dir(source))
    gene_pathway, gene_gene, genes = _relation_frames(kegg, by_symbol.columns)
    logger.info("Using %d pathway genes present in both KEGG and Toil expression.", len(genes))
    sample_ids = labels["sample_id"].tolist()
    expression_aligned = _align_matrix(by_symbol, sample_ids, genes)
    empty = _align_matrix(None, sample_ids, genes)
    logger.info(
        "CNV and mutation are not in the Toil RNA-seq matrix; both channels are zero."
    )
    builder = precompute_pathway_structures(
        destination, dataset, kegg, genes, gene_pathway, gene_gene
    )
    saved_ids = write_sample_graphs(
        builder, labels, expression_aligned, empty, empty, destination
    )
    saved = set(saved_ids)
    labels = labels[labels["sample_id"].isin(saved)].reset_index(drop=True)
    keep = labels["sample_id"].tolist()
    expression_aligned = expression_aligned.loc[keep]
    empty = empty.loc[keep]
    empty.loc[:, :] = 0.0
    write_outputs(destination, labels, expression_aligned, empty, empty)
    write_id_mappings(destination, labels, builder)
    logger.info(
        "Finished %s GTEx classification prep: %d tumors, %d GTEx normals, %d donors. Output: %s",
        dataset,
        int((labels["label"] == 1).sum()),
        int((labels["label"] == 0).sum()),
        labels["patient_id"].nunique(),
        destination,
    )
    return destination


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for ``python -m data_processing.prepare_toil_gtex``."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare TCGA primary tumor vs GTEx normal graphs from the Toil "
            "RNA-seq recompute. Adjacent TCGA normals are not the healthy class."
        )
    )
    parser.add_argument("--dataset", required=True, help="Cohort code, for example PRAD.")
    parser.add_argument(
        "--primary-site",
        required=True,
        help="Toil _primary_site value, for example Prostate.",
    )
    parser.add_argument(
        "--toil-dir",
        default=None,
        help="Directory with the phenotype, probe map, and TPM matrix.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: moghet/data/processed/<DATASET>_gtex_cls.",
    )
    parser.add_argument("--kegg-dir", default=None, help="KEGG directory. Optional.")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    prepare_toil_gtex(
        args.dataset,
        args.primary_site,
        toil_dir=Path(args.toil_dir) if args.toil_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        kegg_dir=Path(args.kegg_dir) if args.kegg_dir else None,
    )


if __name__ == "__main__":
    main()
