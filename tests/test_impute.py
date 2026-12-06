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
from saxpy.hotsax import find_discords_hotsax
from saxpy.impute import interpolate_nan
from saxpy.rra import find_discords_rra
from saxpy.sax import sax_by_chunking, sax_via_window
from saxpy.saxvsm import (
    classification_accuracy,
    classify_series,
    manyseries_to_wordbag,
    series_to_wordbag,
    train_tfidf,
)
from saxpy.saxvsm_optimize import cv_error, optimize_parameters

NAN = math.nan


def _same(a, b):
    return (
        np.array_equal(np.asarray(a), np.asarray(b), equal_nan=False)
        and (np.signbit(np.asarray(a)) == np.signbit(np.asarray(b))).all()
    )


# --- the function itself ------------------------------------------------------------


def test_interior_run_is_a_straight_line():
    assert _same(interpolate_nan([1.0, NAN, NAN, 4.0]), [1.0, 2.0, 3.0, 4.0])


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


def test_leading_and_trailing_runs_take_the_nearest_value():
    assert _same(interpolate_nan([NAN, NAN, -0.0, 2.0, NAN]), [-0.0, -0.0, -0.0, 2.0, 2.0])


def test_several_runs():
    out = interpolate_nan([NAN, 0.0, NAN, 2.0, 5.0, NAN, NAN, NAN, 1.0, NAN, NAN])
    assert out.tolist() == [0.0, 0.0, 1.0, 2.0, 5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0]


def test_single_valid_value_fills_the_series():
    assert _same(interpolate_nan([NAN, NAN, 7.5, NAN]), [7.5] * 4)


def test_no_nan_gives_an_equal_copy():
    x = np.array([3.0, 1.0, 2.0])
    out = interpolate_nan(x)
    assert out is not x and _same(out, x)
    assert interpolate_nan([1, 2, 3]).dtype == np.float64


@pytest.mark.parametrize("series", [[NAN], [NAN] * 5, np.full(10, np.nan)])
def test_all_nan_raises(series):
    with pytest.raises(ValueError, match="no valid"):
        interpolate_nan(series)


def test_input_not_modified():
    x = np.array([1.0, NAN, 3.0])
    interpolate_nan(x)
    assert np.isnan(x[1])


INF = math.inf


@pytest.mark.parametrize(
    "series, message",
    [
        # the vectors jmotif-sax tests (TestInterpolateNaN)
        ([INF, NAN, 3.0], "series must be finite, got Inf at index 0"),
        ([1.0, 2.0, 3.0, -INF], "series must be finite, got -Inf at index 3"),
        ([NAN, INF, 0.0], "series must be finite, got Inf at index 1"),
        ([-INF], "series must be finite, got -Inf at index 0"),
        ([NAN, NAN, INF], "series must be finite, got Inf at index 2"),
        # the first infinite value is named
        ([INF, 1.0, NAN, 3.0, -INF], "series must be finite, got Inf at index 0"),
    ],
)
def test_inf_is_rejected(series, message):
    """Ruling 24: +-Inf is rejected before any NaN is filled in, and a series of NaN and Inf
    gets the Inf message, not the all-NaN one. Before, Inf was kept, a NaN next to it stayed
    NaN, and [inf, 1, nan, 3, -inf] gave [inf, 1, 2, 3, -inf]."""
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

# The second dimension is its own series with its own NaN runs. (A mirror of HOLED would
# not do: interpolating a reversed run starts from the other end and can round differently,
# and the mirrored windows are near-ties that the last bit decides.)
_DIM2 = np.cos(np.arange(160) / 7.0) + np.random.default_rng(12).normal(0, 0.2, 160)
_DIM2[[5, 6, 7, 64, 65, 140]] = NAN
HOLED_2D = np.column_stack([HOLED, _DIM2])
FILLED_2D = np.column_stack([FILLED, interpolate_nan(_DIM2)])

TRAIN = {
    "a": [np.cumsum(_rng.normal(size=64)) for _ in range(3)],
    "b": [np.sin(np.linspace(0, 6, 64)) + _rng.normal(0, 0.1, 64) for _ in range(3)],
}


def _holed(series_list):
    out = []
    for s in series_list:
        s = np.array(s)
        s[[0, 20, 21, 22, 23, 24, 25, 63]] = NAN
        out.append(s)
    return out


TRAIN_HOLED = {k: _holed(v) for k, v in TRAIN.items()}
TRAIN_FILLED = {k: [interpolate_nan(s) for s in v] for k, v in TRAIN_HOLED.items()}
X_HOLED = np.array(TRAIN_HOLED["a"] + TRAIN_HOLED["b"])
X_FILLED = np.array(TRAIN_FILLED["a"] + TRAIN_FILLED["b"])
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
    "sax_by_chunking": lambda s: sax_by_chunking(s, 8, 4),
    "sax_via_window": lambda s: dict(sax_via_window(s, 20, 4, 4, None)),
    "sax_via_window_independent": lambda s: dict(
        sax_via_window(np.column_stack([s, s[::-1]]), 20, 4, 4, None, sax_type="independent")
    ),
    "find_discords_brute_force": lambda s: find_discords_brute_force(s, 20, 2),
    "find_discords_hotsax": lambda s: find_discords_hotsax(s, 20, 2, 4, 4, random_state=0),
    "find_discords_rra": _rra,
    "series_to_wordbag": lambda s: series_to_wordbag(s, 20, 4, 4),
    "classify_series": lambda s: classify_series(s[:64], TFIDF, 20, 4, 4),
}
DATA_ENTRY_POINTS = {
    "manyseries_to_wordbag": lambda d: manyseries_to_wordbag(np.array(d["a"] + d["b"]), 20, 4, 4),
    "train_tfidf": lambda d: train_tfidf(d, 20, 4, 4),
    "classification_accuracy": lambda d: classification_accuracy(d, TFIDF, 20, 4, 4),
    "cv_error": lambda d: cv_error(np.array(d["a"] + d["b"]), Y, (20, 4, 4)),
    "optimize_parameters": lambda d: _opt(np.array(d["a"] + d["b"])),
}


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_entry_point_imputes_nan(name):
    """A series with NaN gives what its imputed copy gives. Before, every window with a
    NaN became zeros (the middle letter), so the words and discords differed."""
    f = ENTRY_POINTS[name]
    assert f(HOLED) == f(FILLED)


@pytest.mark.parametrize("name", sorted(DATA_ENTRY_POINTS))
def test_data_entry_point_imputes_nan(name):
    f = DATA_ENTRY_POINTS[name]
    assert f(TRAIN_HOLED) == f(TRAIN_FILLED)


def test_nan_words_differ_from_zero_windows():
    """The words of the holed series are those of the imputed one, not the middle letter
    that a window with NaN got before."""
    words = sax_via_window(HOLED, 20, 4, 4, None)
    assert not any(15 <= i <= 35 for i in words.get("cccc", []))
    assert words == sax_via_window(FILLED, 20, 4, 4, None)


def test_multidimensional_series_imputed_per_dimension():
    assert dict(sax_via_window(HOLED_2D, 20, 4, 4, None, sax_type="independent")) == dict(
        sax_via_window(FILLED_2D, 20, 4, 4, None, sax_type="independent")
    )
    assert find_discords_brute_force(HOLED_2D, 20, 1) == find_discords_brute_force(FILLED_2D, 20, 1)


ALL_NAN = np.full(160, np.nan)
ALL_NAN_DATA = {"a": [np.full(64, np.nan)] + TRAIN["a"][1:], "b": TRAIN["b"]}


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_all_nan_series_raises(name):
    with pytest.raises(ValueError, match="no valid"):
        ENTRY_POINTS[name](ALL_NAN)


@pytest.mark.parametrize("name", sorted(DATA_ENTRY_POINTS))
def test_all_nan_series_in_data_raises(name):
    with pytest.raises(ValueError, match="no valid"):
        DATA_ENTRY_POINTS[name](ALL_NAN_DATA)


def _with_inf(series, value=INF, at=37):
    s = np.array(series, dtype=float)
    s[at] = value
    return s


def _at(name, i=37):
    """The index a message names: a 2-D (time, dims) series gives (row, column)."""
    return re.escape(f"({i}, 0)" if name == "sax_via_window_independent" else str(i))


@pytest.mark.parametrize("value, sign", [(INF, "Inf"), (-INF, "-Inf")])
@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_entry_point_rejects_inf(name, value, sign):
    """Before, a window holding Inf z-normalized to zeros: brute force and HOT-SAX reported
    the windows next to it as discords at about sqrt(w)."""
    with pytest.raises(
        ValueError, match=f"^series must be finite, got {sign} at index {_at(name)}$"
    ):
        ENTRY_POINTS[name](_with_inf(CLEAN, value))


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_entry_point_rejects_inf_before_imputing(name):
    """With NaN in the series too, Inf is still what is reported."""
    with pytest.raises(ValueError, match=f"^series must be finite, got Inf at index {_at(name)}$"):
        ENTRY_POINTS[name](_with_inf(HOLED))


@pytest.mark.parametrize("name", sorted(DATA_ENTRY_POINTS))
def test_data_entry_point_rejects_inf(name):
    data = {"a": TRAIN["a"][:2] + [_with_inf(TRAIN["a"][2], -INF, 5)], "b": TRAIN["b"]}
    with pytest.raises(ValueError, match="^series must be finite, got -Inf at index 5$"):
        DATA_ENTRY_POINTS[name](data)


def test_two_dimensional_series_names_row_and_column():
    s = np.column_stack([CLEAN, CLEAN[::-1]])
    s[40, 1] = -INF
    s[90, 0] = INF
    with pytest.raises(ValueError, match=r"^series must be finite, got -Inf at index \(40, 1\)$"):
        sax_via_window(s, 20, 4, 4, None, sax_type="independent")


def test_finite_series_is_untouched():
    """The largest finite doubles are not Inf."""
    big = np.array([np.finfo(float).max, -np.finfo(float).max, 0.0])
    assert interpolate_nan(big).tolist() == big.tolist()


def test_nan_only_at_the_first_point_is_imputed():
    """[nan, 1, 2, 3] is [1, 1, 2, 3]: 'ac', not the zeros word 'bb'."""
    assert sax_by_chunking([NAN, 1.0, 2.0, 3.0], 2) == sax_by_chunking([1.0, 1.0, 2.0, 3.0], 2)
    assert sax_by_chunking([NAN, 1.0, 2.0, 3.0], 2) == "ac"


@pytest.mark.parametrize(
    "series, message",
    [
        ([1.7e308, NAN, -1.7e308], "series must be finite, got -Inf at index 1"),
        ([-1.7e308, NAN, 1.7e308], "series must be finite, got Inf at index 1"),
        # the step is finite, but step * (k - i0) overflows before the division
        ([0.0, NAN, NAN, 1e308], "series must be finite, got Inf at index 2"),
    ],
)
def test_overflowing_gap_is_rejected(series, message):
    """Ruling 49: before, the gap was filled with -inf (or inf) and the window z-normalized
    to zeros."""
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        interpolate_nan(series)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        sax_by_chunking(series, 1)


def test_overflowing_gap_in_two_dimensions_names_row_and_column():
    s = np.column_stack([np.zeros(3), [1.7e308, NAN, -1.7e308]])
    with pytest.raises(ValueError, match=r"^series must be finite, got -Inf at index \(1, 1\)$"):
        sax_via_window(s, 2, 2, 3, None, sax_type="independent")


OVERFLOW_ROW = [0.0] * 10 + [1.7e308, NAN, -1.7e308] + [0.0] * 10
OVERFLOW_MESSAGE = r"^series must be finite, got -Inf at index 11$"


def test_overflowing_gap_in_sax_vsm_data_is_rejected():
    """SAX-VSM imputes each series on its own. cv_error returns 1.0 for paa > win before any
    SAX work, so only the check after imputing each series can catch the gap there."""
    rows = [list(np.random.default_rng(k).standard_normal(23).cumsum()) for k in range(5)]
    data = np.array(rows + [OVERFLOW_ROW])
    labels = np.array(["a"] * 3 + ["b"] * 3)
    with pytest.raises(ValueError, match=OVERFLOW_MESSAGE):
        cv_error(data, labels, (10, 20, 4))
    with pytest.raises(ValueError, match=OVERFLOW_MESSAGE):
        train_tfidf({"a": rows[:3], "b": rows[3:] + [OVERFLOW_ROW]}, 10, 4, 4)


def test_large_finite_gap_is_filled():
    """A gap that does not overflow is filled as before: halfway between 8e307 and -8e307.
    ([1e308, nan, -1e308] overflows: the step -2e308 is beyond the largest double.)"""
    assert interpolate_nan([8e307, NAN, -8e307]).tolist() == [8e307, 0.0, -8e307]
    with pytest.raises(ValueError, match="got -Inf at index 1"):
        interpolate_nan([1e308, NAN, -1e308])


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


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_entry_point_leaves_input_unchanged(name):
    x = HOLED.copy()
    ENTRY_POINTS[name](x)
    assert np.array_equal(x, HOLED, equal_nan=True)


@pytest.mark.parametrize("name", sorted(DATA_ENTRY_POINTS))
def test_data_entry_point_leaves_input_unchanged(name):
    d = {k: [s.copy() for s in v] for k, v in TRAIN_HOLED.items()}
    DATA_ENTRY_POINTS[name](d)
    for k in d:
        for s, t in zip(d[k], TRAIN_HOLED[k], strict=True):
            assert np.array_equal(s, t, equal_nan=True)


def test_list_input_is_imputed():
    assert sax_via_window(HOLED.tolist(), 20, 4, 4, None) == sax_via_window(FILLED, 20, 4, 4, None)
