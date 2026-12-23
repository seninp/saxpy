"""NaN is imputed by linear interpolation before any SAX, discord or SAX-VSM work.

A NaN run between valid values at i0 and i1 gets ``x[i0] + (x[i1] - x[i0]) * (k - i0) /
(i1 - i0)`` in that order; leading and trailing NaN take the nearest valid value; a series
with no valid value raises ValueError. jmotif-sax and jmotif-R use the same arithmetic.
Before, a window holding NaN z-normalized to zeros and took the middle letter, and an
all-NaN series gave words or discords instead of an error.
"""

import math
import re

import numpy as np
import pytest

import saxpy
from saxpy.discord import find_discords_brute_force
from saxpy.impute import interpolate_nan
from saxpy.rra import find_discords_rra
from saxpy.sax import sax_by_chunking, sax_via_window
from saxpy.saxvsm import (
    classification_accuracy,
    manyseries_to_wordbag,
    series_to_wordbag,
    train_tfidf,
)
from saxpy.saxvsm_optimize import cv_error, optimize_parameters

NAN = math.nan


# --- the function itself ------------------------------------------------------------


def test_interior_values_follow_the_shared_evaluation_order():
    """((x1 - x0) * (k - i0)) / (i1 - i0), then x0 + that. Other orders round differently:
    x0 + (x1 - x0) * ((k - i0) / (i1 - i0)) gives -0.7827999999999999 at k = 3 and
    x0 * (1 - t) + x1 * t gives -0.7828."""
    out = interpolate_nan([-2.62, NAN, NAN, NAN, NAN, 0.442])
    assert out.tolist() == [
        -2.62,
        -2.0076,
        -1.3952,
        -0.7828000000000002,
        -0.17039999999999988,
        0.442,
    ]
    out = interpolate_nan([4.159] + [NAN] * 6 + [-0.259])
    assert out.tolist()[1:-1] == [
        3.5278571428571426,
        2.8967142857142854,
        2.265571428571428,
        1.6344285714285713,
        1.0032857142857141,
        0.37214285714285644,
    ]


def test_input_not_modified():
    x = np.array([1.0, NAN, 3.0])
    interpolate_nan(x)
    assert np.isnan(x[1])


INF = math.inf


@pytest.mark.parametrize(
    "series, message",
    [
        # one of the vectors jmotif-sax tests (TestInterpolateNaN)
        ([NAN, INF, 0.0], "series must be finite, got Inf at index 1"),
    ],
)
def test_inf_next_to_a_nan_is_rejected_before_the_nan_is_filled(series, message):
    """Ruling 24: Inf is rejected before any NaN is filled in. Before, Inf was kept and a NaN
    next to it stayed NaN."""
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        interpolate_nan(series)


def test_rejects_2d():
    with pytest.raises(ValueError, match="1-D"):
        interpolate_nan(np.zeros((3, 2)))


def test_exported_from_package():
    assert saxpy.interpolate_nan is interpolate_nan


# --- the entry points ----------------------------------------------------------------

_rng = np.random.default_rng(11)
CLEAN = np.sin(np.arange(160) / 5.0) + _rng.normal(0, 0.2, 160)
CLEAN[95:100] += 2.0  # a bump, so discord searches have a clear answer
HOLED = CLEAN.copy()
HOLED[[0, 1, 30, 31, 32, 33, 34, 35, 70, 120, 121, 159]] = NAN
FILLED = interpolate_nan(HOLED)


TRAIN = {
    "a": [np.cumsum(_rng.normal(size=64)) for _ in range(3)],
    "b": [np.sin(np.linspace(0, 6, 64)) + _rng.normal(0, 0.1, 64) for _ in range(3)],
}


Y = np.array(["a"] * 3 + ["b"] * 3)
TFIDF = train_tfidf(TRAIN, 20, 4, 4, "exact", 0.01)


def _rra(s):
    return [
        (d.start, d.end, d.nn_distance)
        for d in find_discords_rra(s, 20, 4, 4, nr_strategy="none", num_discords=2)
    ]


def _opt(x):
    out = optimize_parameters(x, Y, bounds=((10, 30), (2, 6), (2, 6)), max_fun=5)
    return (out["window_size"], out["paa_size"], out["alphabet_size"], out["cv_error"])


# Each entry point, called on a series (or data set) of the given kind.
ENTRY_POINTS = {
    "sax_via_window_independent": lambda s: dict(
        sax_via_window(np.column_stack([s, s[::-1]]), 20, 4, 4, None, sax_type="independent")
    ),
    "find_discords_brute_force": lambda s: find_discords_brute_force(s, 20, 2),
    "find_discords_rra": _rra,
    "series_to_wordbag": lambda s: series_to_wordbag(s, 20, 4, 4),
}
DATA_ENTRY_POINTS = {
    "manyseries_to_wordbag": lambda d: manyseries_to_wordbag(np.array(d["a"] + d["b"]), 20, 4, 4),
    "classification_accuracy": lambda d: classification_accuracy(d, TFIDF, 20, 4, 4),
    "optimize_parameters": lambda d: _opt(np.array(d["a"] + d["b"])),
}


@pytest.mark.parametrize("name", ["find_discords_rra"])
def test_rra_imputes_nan(name):
    """A series with NaN gives the discords of its imputed copy. Before, every window with a
    NaN became zeros (the middle letter), so the discords differed."""
    f = ENTRY_POINTS[name]
    assert f(HOLED) == f(FILLED)


ALL_NAN = np.full(160, np.nan)
ALL_NAN_DATA = {"a": [np.full(64, np.nan)] + TRAIN["a"][1:], "b": TRAIN["b"]}


@pytest.mark.parametrize(
    "name",
    [
        "find_discords_brute_force",
        "find_discords_rra",
        "sax_via_window_independent",
        "series_to_wordbag",
    ],
)
def test_all_nan_series_raises(name):
    with pytest.raises(ValueError, match="no valid"):
        ENTRY_POINTS[name](ALL_NAN)


@pytest.mark.parametrize("name", ["manyseries_to_wordbag", "optimize_parameters"])
def test_all_nan_series_in_data_raises(name):
    with pytest.raises(ValueError, match="no valid"):
        DATA_ENTRY_POINTS[name](ALL_NAN_DATA)


def _with_inf(series, value, at):
    s = np.array(series, dtype=float)
    s[at] = value
    return s


@pytest.mark.parametrize("name", ["classification_accuracy"])
def test_classification_accuracy_rejects_inf(name):
    data = {"a": TRAIN["a"][:2] + [_with_inf(TRAIN["a"][2], -INF, 5)], "b": TRAIN["b"]}
    with pytest.raises(ValueError, match="^series must be finite, got -Inf at index 5$"):
        DATA_ENTRY_POINTS[name](data)


def test_two_dimensional_series_names_row_and_column():
    s = np.column_stack([CLEAN, CLEAN[::-1]])
    s[40, 1] = -INF
    s[90, 0] = INF
    with pytest.raises(ValueError, match=r"^series must be finite, got -Inf at index \(40, 1\)$"):
        sax_via_window(s, 20, 4, 4, None, sax_type="independent")


@pytest.mark.parametrize(
    "series, message",
    [
        ([1.7e308, NAN, -1.7e308], "series must be finite, got -Inf at index 1"),
    ],
)
def test_overflowing_gap_is_rejected(series, message):
    """Ruling 49: before, the gap was filled with -inf and the window z-normalized to zeros."""
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        interpolate_nan(series)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        sax_by_chunking(series, 1)


def test_overflowing_gap_in_two_dimensions_names_row_and_column():
    s = np.column_stack([np.zeros(3), [1.7e308, NAN, -1.7e308]])
    with pytest.raises(ValueError, match=r"^series must be finite, got -Inf at index \(1, 1\)$"):
        sax_via_window(s, 2, 2, 3, None, sax_type="independent")


def test_shared_vectors_keep_their_bits():
    """The 1,000 series of the cross-language MINSTD generator (jmotif-R, jmotif-sax and
    saxpy give the same bytes)."""
    import hashlib

    state = 20261205

    def nxt():
        nonlocal state
        state = (16807 * state) % 2147483647
        return state

    out, all_nan = bytearray(), 0
    for _ in range(1000):
        n, p = 1 + nxt() % 64, nxt() % 60
        x = []
        for _ in range(n):
            a, b = nxt(), nxt()
            x.append(NAN if a % 100 < p else ((b % 200001) - 100000) / 1000)
        try:
            out += np.asarray(interpolate_nan(x), dtype="<f8").tobytes()
        except ValueError:
            all_nan += 1
    assert all_nan == 9
    assert (
        hashlib.sha256(out).hexdigest()
        == "426724ada1c52f2e036d43b2ad6c8136985c387795f9288b8fea4592be71f37d"
    )


def test_cv_error_raises_before_its_early_return():
    """cv_error returns 1.0 for paa > win without SAX work; NaN is imputed before that."""
    with pytest.raises(ValueError, match="no valid"):
        cv_error(np.array(ALL_NAN_DATA["a"] + ALL_NAN_DATA["b"]), Y, (10, 20, 4))
