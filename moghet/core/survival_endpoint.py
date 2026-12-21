"""Survival endpoint names shared by the loader, trainers, and label attach."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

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


def supported_survival_endpoints() -> Sequence[str]:
    """Return the endpoint names accepted by ``--endpoint``."""
    return SUPPORTED_SURVIVAL_ENDPOINTS
