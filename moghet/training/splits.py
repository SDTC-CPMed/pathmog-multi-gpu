"""Donor-grouped splits for sample-level classification.

Import ``grouped_train_test_split`` without starting a training run. The
grouping key is the donor ``patient_id`` (TCGA 12-character id). A donor's
tumor and adjacent-normal samples never land on both sides of a split.
Folds are stratified with ``StratifiedGroupKFold`` so a holdout is not
left with a single class.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def grouped_train_test_split(
    ids: Sequence[str],
    groups: Sequence[str],
    labels: Sequence[float],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hold out whole donors with ``StratifiedGroupKFold``.

    Parameters
    ----------
    ids : sequence of str
        One identifier per sample (the graph key).
    groups : sequence of str
        Donor id for each sample, aligned with ``ids``. No donor id is
        returned in both arrays.
    labels : sequence of float
        Binary class label for each sample. 1 is primary tumor and 0 is
        adjacent normal. Both classes are required on each side.
    test_size : float, default=0.2
        Approximate fraction of samples placed in the test split. The fold
        count is ``round(1 / test_size)``, reduced when the minority class
        is smaller than that.
    random_state : int, default=42
        Shuffle seed passed to ``StratifiedGroupKFold``.

    Returns
    -------
    train_ids, test_ids : np.ndarray
        Sample ids. Donors do not overlap, and both arrays contain both classes.
    """
    ids_arr, groups_arr = _aligned_ids_and_groups(ids, groups)
    y = _binary_labels(labels, len(ids_arr))
    train_idx, test_idx = _stratified_holdout_indices(
        y, groups_arr, test_size, random_state
    )
    _assert_groups_disjoint(groups_arr[train_idx], groups_arr[test_idx])
    _assert_both_classes("train", y[train_idx])
    _assert_both_classes("test", y[test_idx])
    return ids_arr[train_idx], ids_arr[test_idx]


def grouped_train_val_test_split(
    ids: Sequence[str],
    groups: Sequence[str],
    labels: Sequence[float],
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified donor split into train, selection-validation, and test.

    The test donors are removed first. Validation is then held out from the
    remainder, so hyperparameter selection never sees the test donors.
    """
    ids_arr, groups_arr = _aligned_ids_and_groups(ids, groups)
    y = _binary_labels(labels, len(ids_arr))
    rest_idx, test_idx = _stratified_holdout_indices(
        y, groups_arr, test_size, random_state
    )
    rest_y = y[rest_idx]
    rest_groups = groups_arr[rest_idx]
    train_local, val_local = _stratified_holdout_indices(
        rest_y, rest_groups, val_size, random_state + 1
    )
    train_idx = rest_idx[train_local]
    val_idx = rest_idx[val_local]
    _assert_groups_disjoint(groups_arr[train_idx], groups_arr[val_idx])
    _assert_groups_disjoint(groups_arr[train_idx], groups_arr[test_idx])
    _assert_groups_disjoint(groups_arr[val_idx], groups_arr[test_idx])
    _assert_both_classes("train", y[train_idx])
    _assert_both_classes("validation", y[val_idx])
    _assert_both_classes("test", y[test_idx])
    return ids_arr[train_idx], ids_arr[val_idx], ids_arr[test_idx]


def grouped_kfold_splits(
    ids: Sequence[str],
    groups: Sequence[str],
    labels: Sequence[float],
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``StratifiedGroupKFold`` over samples. Each donor is entirely train or validation.

    ``random_state`` shuffles donor assignment. Every validation fold keeps
    both classes when the minority class has at least ``n_splits`` samples.
    """
    ids_arr, groups_arr = _aligned_ids_and_groups(ids, groups)
    y = _binary_labels(labels, len(ids_arr))
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    _require_stratified_splits(y, n_splits, "GroupKFold")

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    for train_idx, val_idx in splitter.split(np.zeros(len(ids_arr)), y, groups_arr):
        _assert_groups_disjoint(groups_arr[train_idx], groups_arr[val_idx])
        _assert_both_classes("train", y[train_idx])
        _assert_both_classes("validation", y[val_idx])
        folds.append((ids_arr[train_idx], ids_arr[val_idx]))
    return folds


def prepare_grouped_cv_splits(
    sample_ids: Sequence[str],
    group_ids: Sequence[str],
    labels: Sequence[float],
    n_splits: int,
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, List[Dict[str, List[str]]]]:
    """Held-out donor test set plus stratified train/validation folds.

    The fold dicts use the same keys as survival CV (``train_patient_ids``
    and so on) because those strings are the graph-file keys. For
    classification they are sample ids. Grouping uses ``group_ids`` (donors).

    Returns
    -------
    test_ids : np.ndarray
    fold_splits : list of dict
        Each dict has ``fold``, ``train_patient_ids``, ``val_patient_ids``,
        and ``test_patient_ids``. A donor never appears in more than one of
        train, validation, and test within a fold. Each side contains both
        classes.
    """
    sample_ids_arr, group_ids_arr = _aligned_ids_and_groups(sample_ids, group_ids)
    y = _binary_labels(labels, len(sample_ids_arr))
    id_to_group = {
        str(sample_id): str(group)
        for sample_id, group in zip(sample_ids_arr, group_ids_arr)
    }
    id_to_label = {
        str(sample_id): float(label)
        for sample_id, label in zip(sample_ids_arr, y)
    }

    train_val_ids, test_ids = grouped_train_test_split(
        sample_ids_arr,
        group_ids_arr,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    train_val_groups = np.array([id_to_group[str(sample_id)] for sample_id in train_val_ids])
    train_val_labels = np.array([id_to_label[str(sample_id)] for sample_id in train_val_ids])
    folds = grouped_kfold_splits(
        train_val_ids,
        train_val_groups,
        train_val_labels,
        n_splits=n_splits,
        random_state=random_state,
    )
    test_list = [str(sample_id) for sample_id in test_ids.tolist()]
    test_groups = [id_to_group[sample_id] for sample_id in test_list]

    fold_splits: List[Dict[str, List[str]]] = []
    for fold_idx, (train_ids, val_ids) in enumerate(folds):
        train_list = [str(sample_id) for sample_id in train_ids.tolist()]
        val_list = [str(sample_id) for sample_id in val_ids.tolist()]
        _assert_groups_disjoint(
            [id_to_group[sample_id] for sample_id in train_list],
            test_groups,
        )
        _assert_groups_disjoint(
            [id_to_group[sample_id] for sample_id in val_list],
            test_groups,
        )
        fold_splits.append(
            {
                "fold": fold_idx + 1,
                "train_patient_ids": train_list,
                "val_patient_ids": val_list,
                "test_patient_ids": list(test_list),
            }
        )
    return np.array(test_list), fold_splits


def _aligned_ids_and_groups(
    ids: Sequence[str],
    groups: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    ids_arr = np.asarray([str(value) for value in ids], dtype=object)
    groups_arr = np.asarray([str(value) for value in groups], dtype=object)
    if ids_arr.shape[0] != groups_arr.shape[0]:
        raise ValueError(
            f"ids and groups must have the same length, got {ids_arr.shape[0]} and {groups_arr.shape[0]}"
        )
    if ids_arr.shape[0] == 0:
        raise ValueError("Cannot split an empty id list")
    if len(set(ids_arr.tolist())) != len(ids_arr):
        raise ValueError("ids must be unique")
    if any(group in {"", "nan", "None"} for group in groups_arr.tolist()):
        raise ValueError("group ids contain missing values")
    return ids_arr, groups_arr


def _binary_labels(labels: Sequence[float], n_expected: int) -> np.ndarray:
    y = np.asarray([float(value) for value in labels], dtype=float)
    if y.shape[0] != n_expected:
        raise ValueError(
            f"labels and ids must have the same length, got {y.shape[0]} and {n_expected}"
        )
    if not np.isfinite(y).all():
        raise ValueError("labels contain non-finite values")
    unexpected = sorted(set(y.tolist()) - {0.0, 1.0})
    if unexpected:
        raise ValueError(f"Classification labels must be 0 or 1, found {unexpected}")
    return y


def _minority_count(y: np.ndarray) -> int:
    n_pos = int(np.sum(y >= 0.5))
    n_neg = int(y.shape[0] - n_pos)
    return min(n_pos, n_neg)


def _require_stratified_splits(y: np.ndarray, n_splits: int, what: str) -> None:
    minority = _minority_count(y)
    if minority < n_splits:
        raise ValueError(
            f"{what} needs at least n_splits={n_splits} samples in each class "
            f"so the folds stay stratified, found minority count {minority}."
        )


def _holdout_n_splits(y: np.ndarray, test_size: float) -> int:
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
    requested = max(2, int(round(1.0 / float(test_size))))
    minority = _minority_count(y)
    if minority < 2:
        raise ValueError(
            "StratifiedGroupKFold needs at least 2 samples in each class. "
            f"Minority count is {minority}."
        )
    return min(requested, minority)


def _stratified_holdout_indices(
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_splits = _holdout_n_splits(y, test_size)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=int(random_state)
    )
    train_idx, test_idx = next(
        splitter.split(np.zeros(len(y)), y, groups)
    )
    return np.asarray(train_idx), np.asarray(test_idx)


def _assert_groups_disjoint(groups_a: Sequence[str], groups_b: Sequence[str]) -> None:
    overlap = set(map(str, groups_a)) & set(map(str, groups_b))
    if overlap:
        preview = ", ".join(sorted(overlap)[:5])
        raise RuntimeError(f"Grouped split leaked donors onto both sides: {preview}")


def _assert_both_classes(name: str, labels: np.ndarray) -> None:
    present = {int(value >= 0.5) for value in np.asarray(labels, dtype=float)}
    if present != {0, 1}:
        raise ValueError(
            f"Stratified split produced a single-class {name} side: {sorted(present)}."
        )
