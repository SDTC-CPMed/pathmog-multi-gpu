#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Build tumor-versus-GTEx classification graphs from the UCSC Toil recompute.

The healthy class is GTEx tissue from people without cancer. Label 1 is a
TCGA primary tumor. Label 0 is GTEx normal tissue of the same primary site.
``--include-adjacent`` also puts TCGA solid-tissue normal in label 0, so
both controls share the Toil expression scale. Metastatic samples are left
out. Without that flag, adjacent normals stay out.

Expression is ``TcgaTargetGtex_rsem_gene_tpm``: log2(TPM + 0.001), genes by
Ensembl id. Those ids are mapped to the Hugo symbols used by the KEGG
graphs. CNV and mutation are not in Toil, so those channels are zero.
Clinical fields are not used.

A primary site that contains more than one TCGA ``detailed_category``
(lung, kidney, brain) is rejected unless ``--tcga-disease`` names one of
them. Prostate is a single disease and does not need that flag.

Expected files in ``--toil-dir`` (default ``moghet/data/raw/<DATASET>_toil``):

- ``TcgaTargetGTEX_phenotype.txt.gz``
- ``gencode.v23.annotation.gene.probemap``
- ``TcgaTargetGtex_rsem_gene_tpm.gz``

Run from ``moghet/``::

    python -m data_processing.prepare_toil_gtex --dataset PRAD --primary-site Prostate
    python -m data_processing.prepare_toil_gtex --dataset BRCA --primary-site Breast --include-adjacent

GTEx breast normals include many male donors, while TCGA breast tumors and
adjacent normals are almost all female. A pooled breast run can therefore
separate the classes with sex-linked genes. The prep warns when the recorded
sex mix of the two classes differs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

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
ADJACENT_SAMPLE_TYPE = "Solid Tissue Normal"
TCGA_STUDY = "TCGA"
GTEX_STUDY = "GTEX"
GTEX_HEALTHY_NOTE = (
    "Normal Tissue samples are GTEx donors without cancer, not adjacent "
    "normals from tumor-bearing TCGA donors."
)
POOLED_NORMAL_NOTE = (
    "Label 0 combines GTEx normal tissue and TCGA solid tissue normal. "
    "Both use Toil log2(TPM + 0.001). Metastatic samples are excluded."
)


def default_toil_dir(dataset: str) -> Path:
    """Return ``moghet/data/raw/<DATASET>_toil``."""
    return moghet_dir() / "data" / "raw" / f"{dataset.strip().upper()}_toil"


def default_output_dir(dataset: str, include_adjacent: bool = False) -> Path:
    """Return the processed directory for a Toil classification build.

    Parameters
    ----------
    dataset : str
        Cohort code, for example ``PRAD``.
    include_adjacent : bool, default=False
        When True, the directory is ``<DATASET>_pooled_cls`` because label 0
        contains both GTEx normals and TCGA adjacent normals.
    """
    suffix = "pooled_cls" if include_adjacent else "gtex_cls"
    return project_root() / "moghet" / "data" / "processed" / f"{dataset.strip().upper()}_{suffix}"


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


def _require_both_classes(
    labels: pd.DataFrame,
    stage: str,
    *,
    include_adjacent: bool = False,
) -> None:
    """Raise when a label table has lost the tumor class or the normal class."""
    found = {int(value) for value in labels["label"].tolist()}
    if found != {0, 1}:
        normal_name = (
            "non-tumor samples (GTEx normal tissue or TCGA solid tissue normal)"
            if include_adjacent
            else "GTEx normals"
        )
        raise ValueError(
            f"{stage} must contain both {normal_name} and TCGA primary tumors. "
            f"Found labels {sorted(found)}."
        )


def _reject_pooled_without_gtex(include_adjacent: bool, n_gtex: int, stage: str) -> None:
    """Refuse a pooled build whose label 0 contains no GTEx tissue."""
    if include_adjacent and int(n_gtex) == 0:
        raise ValueError(
            f"{stage} has no GTEx normal tissue. --include-adjacent pools GTEx "
            "with adjacent normal and needs at least one GTEx sample."
        )


def _class_counts(labels: pd.DataFrame) -> tuple:
    """Return tumor, GTEx, and adjacent-normal counts."""
    return (
        int((labels["label"] == 1).sum()),
        int((labels["sample_type"] == NORMAL_SAMPLE_TYPE).sum()),
        int((labels["sample_type"] == ADJACENT_SAMPLE_TYPE).sum()),
    )


def _warn_sex_imbalance(chosen: pd.DataFrame, primary_site: str) -> None:
    """Warn when the two classes have different recorded sex mixes.

    Parameters
    ----------
    chosen : pandas.DataFrame
        Phenotype rows that will become the label table. ``_gender`` is
        optional. Blank sexes are ignored.
    primary_site : str
        Site name used in the warning.
    """
    if "_gender" not in chosen.columns:
        return
    gender = _clean_text(chosen, "_gender")
    recorded = gender[gender != ""]
    if recorded.empty:
        return
    sample_type = _clean_text(chosen, "_sample_type")

    def _counts(mask: pd.Series) -> Optional[tuple]:
        values = gender.loc[mask]
        values = values[values != ""]
        if values.empty:
            return None
        female = values.str.casefold().isin({"female", "f"})
        return int(female.sum()), int((~female).sum())

    tumor = _counts(sample_type == TUMOR_SAMPLE_TYPE)
    other = _counts(sample_type != TUMOR_SAMPLE_TYPE)
    if tumor is None or other is None:
        return
    tumor_n = tumor[0] + tumor[1]
    other_n = other[0] + other[1]
    if abs(tumor[0] / tumor_n - other[0] / other_n) < 0.25:
        return
    logger.warning(
        "Sex mix differs between classes at %s: tumors %d female / %d male, "
        "non-tumor %d female / %d male. Sex-linked genes can separate the classes.",
        primary_site.strip(),
        tumor[0],
        tumor[1],
        other[0],
        other[1],
    )


def _clean_text(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return a stripped string column, or blanks when the column is absent."""
    if column not in frame.columns:
        return pd.Series("", index=frame.index, dtype=object)
    return frame[column].fillna("").astype(str).str.strip()


def select_toil_labels(
    phenotype: pd.DataFrame,
    primary_site: str,
    tcga_disease: Optional[str] = None,
    include_adjacent: bool = False,
) -> pd.DataFrame:
    """Keep TCGA primary tumors and non-tumor tissue for one primary site.

    Parameters
    ----------
    phenotype : pandas.DataFrame
        Toil phenotype with ``_primary_site``, ``_sample_type``, and ``_study``.
        ``detailed_category`` is required when a site contains more than one
        TCGA disease or when ``tcga_disease`` is set.
    primary_site : str
        Value of ``_primary_site``, matched without regard to case.
    tcga_disease : str, optional
        ``detailed_category`` of the TCGA disease to keep, for example
        ``Lung Adenocarcinoma``. GTEx normals stay selected by primary site.
        Adjacent normals, when requested, are limited to the same disease.
    include_adjacent : bool, default=False
        When True, TCGA solid tissue normal joins GTEx normal tissue in
        label 0. Metastatic samples stay out.

    Returns
    -------
    pandas.DataFrame
        Columns ``sample_id``, ``patient_id``, ``label``, ``sample_type``.
        Label 1 is primary tumor. Label 0 is GTEx normal tissue, plus
        TCGA solid tissue normal when ``include_adjacent`` is set.
    """
    required = ["_primary_site", "_sample_type", "_study"]
    missing = [column for column in required if column not in phenotype.columns]
    if missing:
        raise ValueError(f"Phenotype is missing {missing}.")
    site = _clean_text(phenotype, "_primary_site").str.casefold()
    wanted = site == primary_site.strip().casefold()
    subset = phenotype.loc[wanted]
    study = _clean_text(subset, "_study")
    sample_type = _clean_text(subset, "_sample_type")
    disease = _clean_text(subset, "detailed_category")
    tumor = (study == TCGA_STUDY) & (sample_type == TUMOR_SAMPLE_TYPE)
    normal = (study == GTEX_STUDY) & (sample_type == NORMAL_SAMPLE_TYPE)
    adjacent = (study == TCGA_STUDY) & (sample_type == ADJACENT_SAMPLE_TYPE)
    disease_rows = tumor | adjacent if include_adjacent else tumor
    tcga_diseases = sorted({value for value in disease.loc[disease_rows].tolist() if value})
    chosen_disease = "" if tcga_disease is None else str(tcga_disease).strip()
    if chosen_disease:
        if "detailed_category" not in phenotype.columns:
            raise ValueError(
                "Phenotype has no detailed_category column, so tcga_disease cannot be applied."
            )
        disease_match = disease.str.casefold() == chosen_disease.casefold()
        if not bool((tumor & disease_match).any()):
            raise ValueError(
                f"No TCGA primary tumors with detailed_category {chosen_disease!r} "
                f"at primary site {primary_site.strip()!r}. Found {tcga_diseases}."
            )
        tumor = tumor & disease_match
        adjacent = adjacent & disease_match
    elif len(tcga_diseases) > 1:
        raise ValueError(
            f"Primary site {primary_site.strip()!r} matches multiple TCGA diseases: "
            f"{tcga_diseases}. Pass tcga_disease to choose one."
        )
    if include_adjacent:
        normal = normal | adjacent
    chosen = subset.loc[tumor | normal].copy()
    if chosen.empty:
        normal_name = (
            "GTEx normals or TCGA solid tissue normals"
            if include_adjacent
            else "GTEx normals"
        )
        raise ValueError(
            f"No TCGA primary tumors or {normal_name} for primary site {primary_site!r}."
        )
    _warn_sex_imbalance(chosen, primary_site)
    sample_ids = []
    for sample_id in chosen.index:
        text = standardize_sample_id(sample_id)
        if not text or "/" in text or "\\" in text:
            text = ""
        sample_ids.append(text)
    labels = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "patient_id": [toil_donor_id(sample_id) for sample_id in sample_ids],
            "label": np.where(
                _clean_text(chosen, "_sample_type").to_numpy() == TUMOR_SAMPLE_TYPE,
                1,
                0,
            ),
            "sample_type": _clean_text(chosen, "_sample_type").to_numpy(),
        }
    )
    labels = labels[(labels["sample_id"] != "") & (labels["patient_id"] != "")]
    labels = labels.drop_duplicates("sample_id").sort_values("sample_id").reset_index(drop=True)
    _require_both_classes(labels, "Toil selection", include_adjacent=include_adjacent)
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


def _symbol_lookup(symbol_by_ensembl: pd.Series) -> Dict[str, str]:
    """Return the first non-blank Hugo symbol for each exact or bare Ensembl id.

    A probe-map id ``ENSG0001.5`` is stored under that key and under
    ``ENSG0001``, so an expression row ``ENSG0001.9`` still resolves.
    """
    lookup: Dict[str, str] = {}
    for gene_id, symbol in symbol_by_ensembl.items():
        key = str(gene_id).strip()
        if not key or pd.isna(symbol):
            continue
        text = str(symbol).strip()
        if not text:
            continue
        bare = key.split(".", 1)[0]
        for alias in (key, bare):
            if alias not in lookup:
                lookup[alias] = text
    return lookup


def collapse_to_symbols(expression: pd.DataFrame, symbol_by_ensembl: pd.Series) -> pd.DataFrame:
    """Return samples by Hugo symbol, one row per symbol.

    Parameters
    ----------
    expression : pandas.DataFrame
        Index is Ensembl gene id. Columns are sample ids. Values are
        log2(TPM + 0.001). Duplicate index labels are kept as separate rows.
    symbol_by_ensembl : pandas.Series
        Ensembl id to Hugo symbol. A versioned expression id also matches
        the bare id when the probe-map version differs.

    Returns
    -------
    pandas.DataFrame
        Index is sample id. Columns are Hugo symbols. When several Ensembl
        ids share a symbol, the id with the highest mean expression is kept.
    """
    lookup = _symbol_lookup(symbol_by_ensembl)
    symbols = []
    for gene_id in expression.index.astype(str):
        symbol = lookup.get(gene_id)
        if symbol is None:
            symbol = lookup.get(gene_id.split(".", 1)[0])
        symbols.append(symbol if symbol is not None else np.nan)
    mask = pd.notna(pd.Series(symbols)).to_numpy()
    if not bool(mask.any()):
        raise ValueError("No Ensembl ids in the expression matrix matched a Hugo symbol.")
    positions = np.flatnonzero(mask)
    kept = expression.iloc[positions].copy()
    kept["_symbol"] = [symbols[int(position)] for position in positions]
    value_columns = [column for column in kept.columns if column != "_symbol"]
    means = kept.loc[:, value_columns].mean(axis=1, skipna=True).to_numpy(dtype=float)
    order = np.argsort(np.where(np.isnan(means), np.inf, -means), kind="mergesort")
    kept = kept.iloc[order]
    kept = kept.drop_duplicates("_symbol", keep="first")
    collapsed = kept.drop(columns="_symbol").T
    collapsed.columns = kept["_symbol"].to_numpy()
    collapsed.index.name = "sample_id"
    return collapsed.apply(pd.to_numeric, errors="coerce")


def match_expression_columns(wanted: Sequence[str], columns: Sequence[str]) -> Dict[str, str]:
    """Map each requested sample id to a column of the Toil matrix.

    An exact column name wins. Otherwise a longer TCGA aliquot is used when
    ``standardize_sample_id`` of that header equals the requested id, so
    ``TCGA-XX-XXXX-01A`` still fills ``TCGA-XX-XXXX-01``.

    Parameters
    ----------
    wanted : sequence of str
        Standardized sample ids from the label table.
    columns : sequence of str
        Expression header names, without the gene-id column.

    Returns
    -------
    dict
        Requested sample id to the header column that holds it.
    """
    exact = {str(column) for column in columns}
    by_standard: Dict[str, str] = {}
    for column in columns:
        key = standardize_sample_id(column)
        if key and key not in exact and key not in by_standard:
            by_standard[key] = str(column)
    return {
        sample_id: sample_id if sample_id in exact else by_standard[sample_id]
        for sample_id in wanted
        if sample_id in exact or sample_id in by_standard
    }


def read_toil_expression(path: Path, sample_ids: Iterable[str]) -> pd.DataFrame:
    """Read selected samples from the genes-by-samples Toil TPM matrix.

    Parameters
    ----------
    path : pathlib.Path
        Gzipped ``TcgaTargetGtex_rsem_gene_tpm`` table.
    sample_ids : iterable of str
        Sample ids to keep. Ids absent from the matrix are omitted.
        Columns are renamed to the requested ids when the header is a
        longer TCGA aliquot.

    Returns
    -------
    pandas.DataFrame
        Index is Ensembl gene id. Columns are the requested sample ids that
        were present.
    """
    wanted = [str(sample_id) for sample_id in sample_ids]
    header = pd.read_csv(path, sep="\t", nrows=0)
    gene_column = str(header.columns[0])
    sample_columns = [str(column) for column in header.columns[1:]]
    matched = match_expression_columns(wanted, sample_columns)
    present = [sample_id for sample_id in wanted if sample_id in matched]
    raw_columns = [matched[sample_id] for sample_id in present]
    missing = len(wanted) - len(present)
    if not present:
        raise ValueError(f"None of the {len(wanted)} sample ids are columns of {path}.")
    if missing:
        logger.warning("%d selected samples are absent from %s.", missing, path.name)
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=[gene_column, *raw_columns],
        index_col=0,
        dtype={gene_column: str},
    )
    frame.index = frame.index.astype(str)
    frame = frame.loc[:, raw_columns]
    frame.columns = present
    return frame.apply(pd.to_numeric, errors="coerce")


def prepare_toil_gtex(
    dataset: str,
    primary_site: str,
    toil_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    kegg_dir: Optional[Path] = None,
    tcga_disease: Optional[str] = None,
    include_adjacent: bool = False,
) -> Path:
    """Write tumor-versus-non-tumor graphs for one Toil primary site.

    Parameters
    ----------
    dataset : str
        Cohort code used in the output directory name, for example ``PRAD``.
    primary_site : str
        ``_primary_site`` value in the Toil phenotype, for example ``Prostate``.
    toil_dir : pathlib.Path, optional
        Directory with the phenotype, probe map, and TPM matrix.
    output_dir : pathlib.Path, optional
        Defaults to ``moghet/data/processed/<DATASET>_gtex_cls``, or
        ``<DATASET>_pooled_cls`` when ``include_adjacent`` is set.
    kegg_dir : pathlib.Path, optional
        KEGG directory. Defaults to the directory used by classification prep.
    tcga_disease : str, optional
        ``detailed_category`` used when the primary site covers more than
        one TCGA cancer type.
    include_adjacent : bool, default=False
        When True, TCGA solid tissue normal is label 0 together with GTEx.

    Returns
    -------
    pathlib.Path
        The output directory.
    """
    dataset = dataset.strip().upper()
    if not dataset:
        raise ValueError("dataset is required.")
    source = Path(toil_dir) if toil_dir is not None else default_toil_dir(dataset)
    destination = (
        Path(output_dir)
        if output_dir is not None
        else default_output_dir(dataset, include_adjacent=include_adjacent)
    )
    if (destination / "patient_survival.csv").exists() and not destination.name.endswith("_cls"):
        raise ValueError(
            f"{destination} contains patient_survival.csv. Toil prep writes "
            "to a separate <DATASET>_gtex_cls or <DATASET>_pooled_cls directory "
            "and does not overwrite survival outputs."
        )
    phenotype_path = source / PHENOTYPE_NAME
    probemap_path = source / PROBEMAP_NAME
    expression_path = source / EXPRESSION_NAME
    for path in (phenotype_path, probemap_path, expression_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Toil file: {path}")

    phenotype = load_toil_phenotype(phenotype_path)
    labels = select_toil_labels(
        phenotype,
        primary_site,
        tcga_disease=tcga_disease,
        include_adjacent=include_adjacent,
    )
    n_tumor, n_gtex, n_adjacent = _class_counts(labels)
    logger.info(
        "Selected %d TCGA primary tumors, %d GTEx normals, and %d adjacent normals at %s.",
        n_tumor,
        n_gtex,
        n_adjacent,
        primary_site,
    )
    _reject_pooled_without_gtex(include_adjacent, n_gtex, "Toil selection")
    if include_adjacent and n_adjacent == 0:
        logger.warning("include_adjacent is set, but no solid tissue normal rows were selected.")
    expression = read_toil_expression(expression_path, labels["sample_id"])
    symbols = load_symbol_map(probemap_path)
    by_symbol = collapse_to_symbols(expression, symbols)
    labels = labels[labels["sample_id"].isin(by_symbol.index)].reset_index(drop=True)
    _require_both_classes(labels, "Expression subset", include_adjacent=include_adjacent)
    _, n_gtex, _ = _class_counts(labels)
    _reject_pooled_without_gtex(include_adjacent, n_gtex, "Expression subset")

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
    _require_both_classes(labels, "Graph writing", include_adjacent=include_adjacent)
    _, n_gtex, n_adjacent = _class_counts(labels)
    _reject_pooled_without_gtex(include_adjacent, n_gtex, "Graph writing")
    if include_adjacent and n_adjacent == 0:
        logger.warning(
            "include_adjacent is set, but no solid tissue normal rows remained after filtering."
        )
    if include_adjacent and n_gtex > 0 and n_adjacent > 0:
        note = POOLED_NORMAL_NOTE
    else:
        note = GTEX_HEALTHY_NOTE
    keep = labels["sample_id"].tolist()
    expression_aligned = expression_aligned.loc[keep]
    empty = empty.loc[keep]
    empty.loc[:, :] = 0.0
    write_outputs(
        destination,
        labels,
        expression_aligned,
        empty,
        empty,
        note=note,
    )
    write_id_mappings(destination, labels, builder)
    logger.info(
        "Finished %s Toil classification prep: %d tumors, %d GTEx normals, "
        "%d adjacent normals, %d donors. Output: %s",
        dataset,
        int((labels["label"] == 1).sum()),
        int((labels["sample_type"] == NORMAL_SAMPLE_TYPE).sum()),
        int((labels["sample_type"] == ADJACENT_SAMPLE_TYPE).sum()),
        labels["patient_id"].nunique(),
        destination,
    )
    return destination


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for ``python -m data_processing.prepare_toil_gtex``."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare TCGA primary tumor vs non-tumor graphs from the Toil "
            "RNA-seq recompute. Label 0 is GTEx normal tissue. "
            "--include-adjacent adds TCGA solid tissue normal to that class."
        )
    )
    parser.add_argument("--dataset", required=True, help="Cohort code, for example PRAD.")
    parser.add_argument(
        "--primary-site",
        required=True,
        help="Toil _primary_site value, for example Prostate.",
    )
    parser.add_argument(
        "--tcga-disease",
        default=None,
        help=(
            "Toil detailed_category to keep when a primary site covers more "
            "than one TCGA cancer type, for example 'Lung Adenocarcinoma'."
        ),
    )
    parser.add_argument(
        "--toil-dir",
        default=None,
        help="Directory with the phenotype, probe map, and TPM matrix.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory. Default: moghet/data/processed/<DATASET>_gtex_cls, "
            "or <DATASET>_pooled_cls when --include-adjacent is set."
        ),
    )
    parser.add_argument("--kegg-dir", default=None, help="KEGG directory. Optional.")
    parser.add_argument(
        "--include-adjacent",
        action="store_true",
        help=(
            "Put TCGA solid tissue normal in label 0 with GTEx normal tissue. "
            "Expression stays on the Toil TPM scale. Writes <DATASET>_pooled_cls "
            "unless --output-dir is set."
        ),
    )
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
        tcga_disease=args.tcga_disease,
        include_adjacent=args.include_adjacent,
    )


if __name__ == "__main__":
    main()
