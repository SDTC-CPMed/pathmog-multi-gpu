"""Attach extra survival endpoints onto an existing ``patient_survival.csv``.

This path does not rebuild graphs. It keeps the current ``OS`` and
``OS.time`` columns and writes ``PFI`` and ``PFI.time`` for the same
patient ids from a Xena-style survival table.

Run from the ``moghet/`` directory::

    python -m data_processing.attach_survival_endpoints --dataset PRAD
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from core.survival_endpoint import resolve_survival_endpoint, survival_endpoint_columns
from data_processing.data_preparation import standardize_patient_id
from data_processing.prepare_classification import default_raw_dir

logger = logging.getLogger(__name__)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PACKAGE_ROOT.parent


def default_processed_dir(dataset: str) -> Path:
    """Return ``moghet/data/processed/<DATASET>``."""
    return _PACKAGE_ROOT / "data" / "processed" / dataset.strip().upper()


def survival_file_candidates(dataset: str) -> tuple[Path, ...]:
    """Return raw survival-table paths searched for ``dataset``.

    Folder names follow the shared raw-dir mapping, so ``COAD`` looks under
    ``Colon``, ``KIRC`` under ``Kidney``, ``OV`` under ``Ovarian``, and
    ``LIHC`` under ``liver``. The unmapped cohort code is also searched.
    """
    cohort = dataset.strip().upper()
    name = f"{cohort}_survival.txt"
    mapped_raw = default_raw_dir(cohort)
    folders = []
    for folder in (mapped_raw.name, cohort):
        if folder not in folders:
            folders.append(folder)
    candidates: list[Path] = []
    for folder in folders:
        candidates.append(_PACKAGE_ROOT / "data" / "raw" / folder / name)
        candidates.append(_PROJECT_ROOT / "data" / folder / name)
    # Keep mapped raw dir first even if default_raw_dir ever diverges.
    ordered = [mapped_raw / name]
    for path in candidates:
        if path not in ordered:
            ordered.append(path)
    return tuple(ordered)


def default_survival_file(dataset: str) -> Path:
    """Find the raw survival table for ``dataset``.

    Search order uses the shared raw-folder mapping, then the cohort code,
    under ``moghet/data/raw`` and ``<project>/data``.
    """
    cohort = dataset.strip().upper()
    candidates = survival_file_candidates(cohort)
    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Raw survival file for {cohort} was not found. Searched: {searched}."
    )


def parse_endpoint_table(
    surv_df: pd.DataFrame,
    endpoint: str,
) -> pd.DataFrame:
    """Keep valid endpoint rows and the first row per patient.

    Parameters
    ----------
    surv_df : pandas.DataFrame
        Survival table with ``_PATIENT`` or ``sample``, plus the endpoint
        event and time columns.
    endpoint : str
        ``OS`` or ``PFI``.

    Returns
    -------
    pandas.DataFrame
        Event and time columns indexed by standardized patient id.
    """
    event_col, time_col = survival_endpoint_columns(endpoint)
    if "_PATIENT" in surv_df.columns:
        indexed = surv_df.set_index("_PATIENT")
    elif "sample" in surv_df.columns:
        indexed = surv_df.set_index("sample")
    else:
        raise ValueError(
            "Survival file has no patient id column. Expected '_PATIENT' "
            f"or 'sample', found columns: {list(surv_df.columns)}"
        )
    indexed = indexed[indexed.index.notna()]
    missing = [column for column in (event_col, time_col) if column not in indexed.columns]
    if missing:
        raise ValueError(
            f"Survival file is missing columns {missing} for endpoint "
            f"{resolve_survival_endpoint(endpoint)}."
        )

    valid = indexed.loc[:, [event_col, time_col]].copy()
    valid[event_col] = pd.to_numeric(valid[event_col], errors="coerce")
    valid[time_col] = pd.to_numeric(valid[time_col], errors="coerce")
    valid = valid.dropna(subset=[event_col, time_col])
    valid = valid.loc[valid[event_col].isin([0, 1]) & (valid[time_col] > 0)]
    valid[event_col] = valid[event_col].astype(int)
    valid.index = [standardize_patient_id(pid) for pid in valid.index]
    valid = valid[valid.index.astype(str).str.strip() != ""]
    valid = valid[~valid.index.duplicated(keep="first")]
    return valid


def attach_survival_endpoints(
    processed_dir: Path,
    survival_file: Path,
    endpoints: Sequence[str] = ("PFI",),
    allow_missing: bool = True,
) -> pd.DataFrame:
    """Write endpoint columns onto the existing processed survival table.

    ``OS`` and ``OS.time`` are left unchanged. Graphs are not rebuilt.
    Patients without a valid requested endpoint keep ``NaN`` in those
    columns when ``allow_missing`` is true. Training then drops those
    patients for that endpoint. Missing labels are never filled with a
    fabricated event or time.

    Parameters
    ----------
    processed_dir : pathlib.Path
        Directory that already contains ``patient_survival.csv``.
    survival_file : pathlib.Path
        Raw survival table with the endpoint columns.
    endpoints : sequence of str, default=("PFI",)
        Endpoints to attach. ``OS`` is accepted and still does not replace
        the existing OS columns.
    allow_missing : bool, default=True
        If true, write ``NaN`` for processed patients who lack a valid
        endpoint row. If false, missing labels raise.

    Returns
    -------
    pandas.DataFrame
        Updated survival table indexed by patient id.
    """
    processed_dir = Path(processed_dir)
    survival_file = Path(survival_file)
    survival_path = processed_dir / "patient_survival.csv"
    if not survival_path.is_file():
        raise FileNotFoundError(
            f"Processed survival table not found: {survival_path}. "
            "Refusing to invent labels."
        )
    if not survival_file.is_file():
        raise FileNotFoundError(
            f"Raw survival file not found: {survival_file}. "
            "Refusing to invent labels."
        )

    existing = pd.read_csv(survival_path, index_col=0)
    existing.index = existing.index.astype(str)
    if existing.index.has_duplicates:
        raise ValueError(f"{survival_path} has duplicate patient ids")
    if not {"OS", "OS.time"}.issubset(existing.columns):
        raise ValueError(
            f"{survival_path} must keep OS and OS.time. Found columns: "
            f"{list(existing.columns)}"
        )

    raw = pd.read_csv(survival_file, sep="\t")
    updated = existing.copy()
    original_os = updated.loc[:, ["OS", "OS.time"]].copy()
    attached_any = False

    for endpoint in endpoints:
        resolved = resolve_survival_endpoint(endpoint)
        if resolved == "OS":
            continue
        parsed = parse_endpoint_table(raw, resolved)
        event_col, time_col = survival_endpoint_columns(resolved)
        missing = [pid for pid in updated.index if pid not in parsed.index]
        if missing and not allow_missing:
            preview = ", ".join(missing[:5])
            raise ValueError(
                f"{len(missing)} processed patients have no valid {resolved} "
                f"label in {survival_file}: {preview}"
            )
        if missing:
            preview = ", ".join(missing[:5])
            logger.warning(
                "%s processed patients have no valid %s label in %s; "
                "writing NaN and leaving OS / OS.time unchanged: %s",
                len(missing),
                resolved,
                survival_file,
                preview,
            )
        if parsed.empty and missing:
            raise ValueError(
                f"No processed patient has a valid {resolved} label in "
                f"{survival_file}. Refusing to invent labels."
            )
        updated[event_col] = np.nan
        updated[time_col] = np.nan
        present = [pid for pid in updated.index if pid in parsed.index]
        if present:
            aligned = parsed.loc[present]
            updated.loc[present, event_col] = aligned[event_col].astype(int)
            updated.loc[present, time_col] = aligned[time_col]
        attached_any = True

    if not updated.loc[:, ["OS", "OS.time"]].equals(original_os):
        raise RuntimeError("Attaching endpoints changed OS or OS.time")

    if not attached_any:
        logger.warning(
            "No extra endpoint columns were attached; %s was left unchanged.",
            survival_path,
        )
        return updated

    updated.to_csv(survival_path)
    n_events = int((updated["PFI"] == 1).sum()) if "PFI" in updated.columns else 0
    logger.info(
        "Wrote %s with columns %s (%s patients)",
        survival_path,
        list(updated.columns),
        len(updated),
    )
    if "PFI" in updated.columns:
        n_missing = int(updated["PFI"].isna().sum())
        logger.info(
            "PFI events=%s censored=%s missing=%s",
            n_events,
            int((updated["PFI"] == 0).sum()),
            n_missing,
        )
    return updated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Attach PFI and PFI.time onto an existing patient_survival.csv "
            "without rebuilding graphs or replacing OS columns."
        )
    )
    parser.add_argument("--dataset", default="PRAD", help="TCGA cohort code (default PRAD)")
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Processed cohort directory. Default: moghet/data/processed/<DATASET>",
    )
    parser.add_argument(
        "--survival-file",
        default=None,
        help=(
            "Raw survival table. Default search uses the shared raw-folder "
            "mapping under moghet/data/raw and data/."
        ),
    )
    parser.add_argument(
        "--endpoint",
        default="PFI",
        help="Endpoint to attach (default PFI). OS columns are never replaced.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help=(
            "Write NaN when a processed patient has no valid endpoint row. "
            "This is the default; OS / OS.time stay unchanged."
        ),
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Raise if any processed patient lacks a valid endpoint row.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args(argv)
    processed_dir = (
        Path(args.processed_dir) if args.processed_dir else default_processed_dir(args.dataset)
    )
    survival_file = (
        Path(args.survival_file) if args.survival_file else default_survival_file(args.dataset)
    )
    attach_survival_endpoints(
        processed_dir,
        survival_file,
        endpoints=(args.endpoint,),
        allow_missing=not args.require_complete,
    )


if __name__ == "__main__":
    main()
