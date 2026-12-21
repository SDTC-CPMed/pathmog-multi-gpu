"""Survival endpoint names shared by the loader, trainers, and label attach."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np
import pandas as pd

SUPPORTED_SURVIVAL_ENDPOINTS: Tuple[str, ...] = ("OS", "PFI")
DEFAULT_SURVIVAL_ENDPOINT = "OS"


def resolve_survival_endpoint(endpoint: str | None) -> str:
    """Return a supported endpoint name.

    Parameters
    ----------
    endpoint : str or None
        Endpoint requested by the trainer. ``None`` and blank text become
        ``OS``. Matching is case-insensitive.

    Returns
    -------
    str
        ``OS`` or ``PFI``.

    Raises
    ------
    ValueError
        If ``endpoint`` is not one of the supported names.
    """
    if endpoint is None:
        return DEFAULT_SURVIVAL_ENDPOINT
    text = str(endpoint).strip()
    if text == "":
        return DEFAULT_SURVIVAL_ENDPOINT
    resolved = text.upper()
    if resolved not in SUPPORTED_SURVIVAL_ENDPOINTS:
        supported = ", ".join(SUPPORTED_SURVIVAL_ENDPOINTS)
        raise ValueError(
            f"Unknown survival endpoint {endpoint!r}. Expected one of: {supported}."
        )
    return resolved


def survival_endpoint_columns(endpoint: str | None) -> Tuple[str, str]:
    """Return ``(event_column, time_column)`` for a survival endpoint.

    Parameters
    ----------
    endpoint : str or None
        ``OS`` reads ``OS`` and ``OS.time``. ``PFI`` reads ``PFI`` and
        ``PFI.time``. The Cox loss still receives tensors named ``event``
        and ``time``.

    Returns
    -------
    tuple of str
        Event column and time column on ``patient_survival.csv``.
    """
    resolved = resolve_survival_endpoint(endpoint)
    return resolved, f"{resolved}.time"


def require_survival_endpoint_columns(
    columns: Iterable[str],
    endpoint: str | None,
    *,
    source: str = "patient_survival.csv",
) -> Tuple[str, str]:
    """Raise if the survival table lacks the chosen endpoint columns.

    Parameters
    ----------
    columns : iterable of str
        Column names present on the survival table.
    endpoint : str or None
        Requested endpoint.
    source : str, default="patient_survival.csv"
        Path or label used in the error message.

    Returns
    -------
    tuple of str
        Event column and time column.
    """
    event_col, time_col = survival_endpoint_columns(endpoint)
    present = {str(column) for column in columns}
    missing = [column for column in (event_col, time_col) if column not in present]
    if missing:
        resolved = resolve_survival_endpoint(endpoint)
        raise KeyError(
            f"{source} is missing columns {missing} for endpoint {resolved}. "
            "Attach the endpoint columns without renaming OS / OS.time."
        )
    return event_col, time_col


def survival_endpoint_valid_mask(
    survival_df: pd.DataFrame,
    endpoint: str | None,
) -> pd.Series:
    """Return a boolean mask of rows with a usable event and follow-up time.

    A valid row has event in ``{0, 1}`` and a finite time ``> 0``. ``NaN``,
    non-binary events, and non-positive times are invalid. Callers must
    already have required the endpoint columns.

    Parameters
    ----------
    survival_df : pandas.DataFrame
        Survival table containing the endpoint event and time columns.
    endpoint : str or None
        ``OS`` or ``PFI``.

    Returns
    -------
    pandas.Series
        Boolean mask aligned to ``survival_df.index``.
    """
    event_col, time_col = survival_endpoint_columns(endpoint)
    events = pd.to_numeric(survival_df[event_col], errors="coerce")
    times = pd.to_numeric(survival_df[time_col], errors="coerce")
    return events.isin([0, 1]) & np.isfinite(times.to_numpy()) & (times > 0)


def require_valid_survival_endpoint_values(
    survival_df: pd.DataFrame,
    patient_ids: Iterable,
    endpoint: str | None,
    *,
    source: str = "patient_survival.csv",
) -> None:
    """Raise if any requested patient has an unusable endpoint label.

    Parameters
    ----------
    survival_df : pandas.DataFrame
        Survival table indexed by patient id.
    patient_ids : iterable
        Patient ids that will be read for Cox labels.
    endpoint : str or None
        Active endpoint.
    source : str, default="patient_survival.csv"
        Path or label used in the error message.

    Raises
    ------
    KeyError
        If a requested patient id is absent from ``survival_df``.
    ValueError
        If a requested patient has ``NaN``, a non-binary event, or
        non-positive time for the active endpoint.
    """
    resolved = resolve_survival_endpoint(endpoint)
    require_survival_endpoint_columns(survival_df.columns, resolved, source=source)
    ids = [str(patient_id) for patient_id in patient_ids]
    index = survival_df.index.astype(str)
    missing = [patient_id for patient_id in ids if patient_id not in set(index)]
    if missing:
        preview = ", ".join(missing[:5])
        raise KeyError(
            f"{source} has no survival row for {len(missing)} requested "
            f"patients: {preview}"
        )
    lookup = survival_df.copy()
    lookup.index = index
    subset = lookup.loc[ids]
    mask = survival_endpoint_valid_mask(subset, resolved)
    if not bool(mask.all()):
        bad = [str(patient_id) for patient_id in subset.index[~mask.to_numpy()][:5]]
        preview = ", ".join(bad)
        raise ValueError(
            f"{source} has invalid {resolved} labels for {int((~mask).sum())} "
            f"requested patients (NaN, event not in {{0, 1}}, or time <= 0): "
            f"{preview}"
        )


def supported_survival_endpoints() -> Sequence[str]:
    """Return the endpoint names accepted by ``--endpoint``."""
    return SUPPORTED_SURVIVAL_ENDPOINTS
