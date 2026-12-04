"""Stratified train, validation, and test indices."""

import numpy as np
from sklearn.model_selection import train_test_split


def split_indices(
    labels: np.ndarray,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split row indices into train, validation, and test.

    ``test_size`` and ``val_size`` are fractions of the full dataset. The
    notebook used ``test_size=0.176`` on the train/val pool as a rounded stand-in
    for ``0.15 / 0.85``. This uses the exact fraction so both held-out sets are
    15% when the class counts divide evenly.
    """
    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1:
        raise ValueError("test_size and val_size must be positive and sum to less than 1.")

    labels = np.asarray(labels)
    indices = np.arange(len(labels))
    trainval_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    relative_val = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=relative_val,
        random_state=random_state,
        stratify=labels[trainval_idx],
    )
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


def assert_classes_present(
    labels: np.ndarray,
    index: np.ndarray,
    split_name: str,
    n_classes: int,
) -> None:
    present = set(np.unique(labels[index]).tolist())
    missing = set(range(n_classes)) - present
    if missing:
        raise RuntimeError(
            f"The {split_name} split is missing class ids {sorted(missing)}. "
            "Each genre needs enough clips to appear in train, validation, and test."
        )
