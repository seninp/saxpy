"""The z-normalization threshold must be finite and > 0 at every public entry point.

At 0 or below, a flat window (SD 0) passed the ``sd >= threshold`` test and was divided
by zero; the NaN result mapped to the top letter (a flat window, w 20, PAA 4, alphabet 4,
gave ``dddd`` at threshold 0 and ``cccc`` at 0.01). A NaN threshold failed every test and
turned every window into zeros. All three now raise ValueError. +Inf, reached by no window,
also turned every window into zeros; it now raises with the same message.
"""

import math

import numpy as np
import pytest

from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax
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
from saxpy.znorm import znorm

BAD = [0, 0.0, -0.0, -0.01, math.nan, math.inf, -math.inf]
GOOD = [0.01, 1e300]

_rng = np.random.default_rng(7)
SERIES = np.cumsum(_rng.normal(size=120))
SERIES[40:60] = 3.0  # a flat stretch: the windows the threshold decides
SERIES_2D = np.column_stack([SERIES, np.cumsum(_rng.normal(size=120))])
TRAIN = {
    "a": [np.cumsum(_rng.normal(size=64)) for _ in range(3)],
    "b": [np.sin(np.linspace(0, 6, 64)) + _rng.normal(0, 0.1, 64) for _ in range(3)],
}
TRAIN_X = np.array(TRAIN["a"] + TRAIN["b"])
TRAIN_Y = np.array(["a"] * 3 + ["b"] * 3)


def _tfidf(t):
    return train_tfidf(TRAIN, 20, 4, 4, "exact", t)


# Every public function that takes a z-normalization threshold, called with threshold t.
ENTRY_POINTS = {
    "znorm": lambda t: znorm(SERIES[:20], t),
    "znorm_2d": lambda t: znorm(SERIES_2D[:20], t),
    "sax_by_chunking": lambda t: sax_by_chunking(SERIES, 4, 4, t),
    "sax_via_window": lambda t: sax_via_window(SERIES, 20, 4, 4, None, t),
    "sax_via_window_independent": lambda t: sax_via_window(
        SERIES_2D, 20, 4, 4, None, t, sax_type="independent"
    ),
    "sax_via_window_repeat": lambda t: sax_via_window(
        SERIES_2D, 20, 4, 4, None, t, sax_type="repeat"
    ),
    "sax_via_window_energy": lambda t: sax_via_window(
        SERIES_2D, 2, 2, 3, None, t, sax_type="energy"
    ),
    "find_discords_brute_force": lambda t: find_discords_brute_force(SERIES, 20, 1, t),
    "find_discords_brute_force_2d": lambda t: find_discords_brute_force(SERIES_2D, 20, 1, t),
    "find_discords_hotsax": lambda t: find_discords_hotsax(SERIES, 20, 1, 4, 4, t),
    "find_discords_hotsax_independent": lambda t: find_discords_hotsax(
        SERIES_2D, 20, 1, 4, 4, t, sax_type="independent"
    ),
    "find_discords_rra": lambda t: find_discords_rra(SERIES, 20, 4, 4, znorm_threshold=t),
    "series_to_wordbag": lambda t: series_to_wordbag(SERIES, 20, 4, 4, "exact", t),
    "manyseries_to_wordbag": lambda t: manyseries_to_wordbag(TRAIN_X, 20, 4, 4, "exact", t),
    "train_tfidf": _tfidf,
    "classify_series": lambda t: classify_series(TRAIN["a"][0], _tfidf(0.01), 20, 4, 4, "exact", t),
    "classification_accuracy": lambda t: classification_accuracy(
        TRAIN, _tfidf(0.01), 20, 4, 4, "exact", t
    ),
    "cv_error": lambda t: cv_error(TRAIN_X, TRAIN_Y, (20, 4, 4), znorm_threshold=t),
    "optimize_parameters": lambda t: optimize_parameters(
        TRAIN_X, TRAIN_Y, bounds=((10, 30), (2, 6), (2, 6)), znorm_threshold=t, max_fun=5
    ),
}


@pytest.mark.parametrize("bad", BAD, ids=repr)
@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_entry_point_rejects_threshold(name, bad):
    with pytest.raises(ValueError, match=r"znorm_threshold must be finite and > 0, got "):
        ENTRY_POINTS[name](bad)


# At 1e300 every 'repeat' vector is zero, so k-means finds one cluster and warns.
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("good", GOOD, ids=repr)
@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_entry_point_accepts_threshold(name, good):
    ENTRY_POINTS[name](good)


@pytest.mark.parametrize(
    "bad, shown", [(0, "0"), (-0.01, "-0.01"), (math.nan, "nan"), (math.inf, "inf")]
)
def test_message_names_the_value(bad, shown):
    with pytest.raises(ValueError, match=rf"^znorm_threshold must be finite and > 0, got {shown}$"):
        znorm([1.0, 2.0, 3.0], bad)


def test_infinite_threshold_rejected():
    """+Inf was allowed: no window reached it, so every window became zeros (``cccc``)."""
    with pytest.raises(ValueError, match=r"^znorm_threshold must be finite and > 0, got inf$"):
        sax_by_chunking(SERIES, 4, 4, math.inf)
    with pytest.raises(ValueError, match=r"^znorm_threshold must be finite and > 0, got inf$"):
        znorm(SERIES[:20], np.float64(np.inf))
    # the largest finite threshold is still accepted
    assert sax_by_chunking(SERIES, 4, 4, np.finfo(float).max) == "cccc"


# Inputs on which the old code did no z-normalization at all, so only an up-front
# check can reject the threshold.
BEFORE_ANY_WORK = {
    "manyseries_to_wordbag_no_rows": lambda t: manyseries_to_wordbag(
        np.empty((0, 64)), 20, 4, 4, "exact", t
    ),
    "train_tfidf_no_classes": lambda t: train_tfidf({}, 20, 4, 4, "exact", t),
    "classification_accuracy_no_series": lambda t: classification_accuracy(
        {}, {}, 20, 4, 4, "exact", t
    ),
    "cv_error_paa_gt_win": lambda t: cv_error(TRAIN_X, TRAIN_Y, (10, 20, 4), znorm_threshold=t),
    "sax_via_window_no_windows": lambda t: sax_via_window(SERIES[:10], 20, 4, 4, None, t),
    "find_discords_brute_force_no_windows": lambda t: find_discords_brute_force(
        SERIES[:10], 20, 1, t
    ),
    "find_discords_rra_no_windows": lambda t: find_discords_rra(
        SERIES[:10], 20, 4, 4, znorm_threshold=t
    ),
    "optimize_parameters_one_class": lambda t: optimize_parameters(
        TRAIN_X, np.array(["a"] * 6), znorm_threshold=t
    ),
}


@pytest.mark.parametrize("bad", [0, math.inf], ids=repr)
@pytest.mark.parametrize("name", sorted(BEFORE_ANY_WORK))
def test_rejected_before_any_work(name, bad):
    with pytest.raises(ValueError, match=rf"znorm_threshold must be finite and > 0, got {bad}"):
        BEFORE_ANY_WORK[name](bad)
