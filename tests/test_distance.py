"""Testing PAA implementation."""

import math

import numpy as np
import pytest

from saxpy import distance


def test_euclidean():
    """Test euclidean distance."""
    # rel 1e-7: the second literal has 7 digits.
    assert pytest.approx(np.sqrt(2), 0.0000001) == distance.euclidean(
        np.array([1.0, 1.0]), np.array([2.0, 2.0])
    )

    a = np.array([0.5, 0.8, 0.9])
    b = np.array([-0.15, 0.38, 0.92])
    assert pytest.approx(0.7741447, 0.0000001) == distance.euclidean(a, b)


def test_early_abandoned():
    """Test euclidean distance."""
    # rel 1e-7: the second literal has 7 digits.
    assert pytest.approx(np.sqrt(2), 0.0000001) == distance.early_abandoned_euclidean(
        np.array([1.0, 1.0]), np.array([2.0, 2.0]), np.inf
    )

    a = np.array([0.5, 0.8, 0.9])
    b = np.array([-0.15, 0.38, 0.92])
    assert pytest.approx(0.7741447, 0.0000001) == distance.early_abandoned_euclidean(a, b, np.inf)

    assert 1 == np.isnan(distance.early_abandoned_euclidean(a, b, 0.1))


def _left_to_right(a, b):
    """Pure-Python reference: jmotif-sax EuclideanDistance order, one addition at a time."""
    s = 0.0
    for x, y in zip(np.ravel(a).tolist(), np.ravel(b).tolist(), strict=True):
        d = x - y
        s += d * d
    return s


def _random_windows():
    """A few hundred windows: lengths 1 to 200, 1-D and (w, 3), scales from 1e-3 to 1e3."""
    rng = np.random.default_rng(20261205)
    cases = []
    for _ in range(300):
        shape = (int(rng.integers(1, 201)),)
        if rng.random() < 0.3:
            shape = (int(rng.integers(1, 61)), 3)
        k = int(rng.integers(1, 9))
        scale = 10.0 ** rng.uniform(-3, 3)
        cases.append(
            (rng.standard_normal((k,) + shape) * scale, rng.standard_normal(shape) * scale)
        )
    return cases


def test_distances_have_the_bits_of_a_left_to_right_sum():
    """jmotif-sax adds the squared differences left to right, then takes the root; np.sum
    adds in pairs and differs in the last bit on about half of these windows (issue #32)."""
    n_pairwise_differs = 0
    for windows, ref in _random_windows():
        expected = [_left_to_right(w, ref) for w in windows]
        sq = distance.squared_distances(windows, ref)
        sq_t = distance.squared_distances_t(windows.reshape(len(windows), -1).T.copy(), ref)
        assert sq.tolist() == expected
        assert sq_t.tolist() == expected
        assert [float(distance.euclidean(w, ref)) for w in windows] == [
            math.sqrt(e) for e in expected
        ]
        n_pairwise_differs += sum(
            float(np.sum((w - ref) ** 2)) != e for w, e in zip(windows, expected, strict=True)
        )
    # the reference is not trivially equal to NumPy's pairwise sum on these inputs
    assert n_pairwise_differs > 100
    assert distance.euclidean(np.array([]), np.array([])) == 0.0
