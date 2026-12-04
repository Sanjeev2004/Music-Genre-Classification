import numpy as np
import pytest

from genre_classifier.split import assert_classes_present, split_indices


def test_default_split_is_stratified_and_exhaustive():
    labels = np.repeat(np.arange(10), 100)
    train, val, test = split_indices(labels, test_size=0.15, val_size=0.15, random_state=42)

    assert len(train) == 700
    assert len(val) == 150
    assert len(test) == 150
    combined = np.concatenate([train, val, test])
    assert sorted(combined.tolist()) == list(range(1000))
    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val) & set(test)) == 0
    for index in (train, val, test):
        counts = np.bincount(labels[index], minlength=10)
        assert counts.min() == counts.max()
        assert_classes_present(labels, index, "check", n_classes=10)


def test_split_repeats_for_the_same_seed():
    labels = np.repeat(np.arange(4), 20)
    first = split_indices(labels, 0.15, 0.15, 42)
    second = split_indices(labels, 0.15, 0.15, 42)
    for left, right in zip(first, second):
        assert np.array_equal(left, right)


def test_split_rejects_sizes_that_consume_the_dataset():
    labels = np.repeat(np.arange(2), 10)
    with pytest.raises(ValueError):
        split_indices(labels, test_size=0.6, val_size=0.5, random_state=0)
