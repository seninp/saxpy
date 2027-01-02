"""The z-normalization threshold must be finite and > 0 at every public entry point.

At 0 or below, a flat window (SD 0) passed the ``sd >= threshold`` test and was divided
by zero; the NaN result mapped to the top letter (a flat window, w 20, PAA 4, alphabet 4,
gave ``dddd`` at threshold 0 and ``cccc`` at 0.01). A NaN threshold failed every test and
turned every window into zeros. All three now raise ValueError. +Inf, reached by no window,
also turned every window into zeros; it now raises with the same message.

A NumPy float32 threshold gives the result of its ``float()`` value.
"""

import math

import numpy as np
import pytest

from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax
from saxpy.rra import RRADiscord, find_discords_rra
from saxpy.sax import sax_by_chunking, sax_via_window
from saxpy.saxvsm import classify_manyseries, manyseries_to_wordbag, train_tfidf
from saxpy.saxvsm_optimize import cv_error, optimize_parameters
from saxpy.znorm import znorm

_rng = np.random.default_rng(7)
SERIES = np.cumsum(_rng.normal(size=120))
SERIES[40:60] = 3.0  # a flat stretch: the windows the threshold decides
_rng.normal(size=120)  # the draws of a removed 2-D series: TRAIN keeps its values of 147117a
TRAIN = {
    "a": [np.cumsum(_rng.normal(size=64)) for _ in range(3)],
    "b": [np.sin(np.linspace(0, 6, 64)) + _rng.normal(0, 0.1, 64) for _ in range(3)],
}
TRAIN_X = np.array(TRAIN["a"] + TRAIN["b"])
TRAIN_Y = np.array(["a"] * 3 + ["b"] * 3)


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
    "classify_manyseries_no_series": lambda t: classify_manyseries([], {}, 20, 4, 4, "exact", t),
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


@pytest.mark.parametrize("bad", [0], ids=repr)
@pytest.mark.parametrize("name", sorted(BEFORE_ANY_WORK))
def test_rejected_before_any_work(name, bad):
    with pytest.raises(ValueError, match=rf"^znorm_threshold must be finite and > 0, got {bad}$"):
        BEFORE_ANY_WORK[name](bad)


# Walks scaled so the target window, RRA span or whole series has SD 0.0099999995: it rounds
# to np.float32(0.01), so NumPy 2.x normalizes it against the raw float32, but lies below
# float(np.float32(0.01)), which leaves it flat.
_FLOAT32_WALK = np.random.default_rng(1).standard_normal(100).cumsum()
_FLOAT32_WINDOW_SERIES = _FLOAT32_WALK * (0.0099999995 / np.std(_FLOAT32_WALK[60:80]))
_FLOAT32_RRA_SERIES = _FLOAT32_WALK * (0.0099999995 / np.std(_FLOAT32_WALK[0:21]))
_FLOAT32_CHUNK_SERIES = _FLOAT32_WALK * (0.0099999995 / np.std(_FLOAT32_WALK))

FLOAT32_THRESHOLD_CASES = [
    pytest.param(
        lambda t: find_discords_hotsax(
            _FLOAT32_WINDOW_SERIES, 20, 5, 4, 4, znorm_threshold=t, random_state=42
        ),
        lambda res: res[0],
        (38, 3.7081951346978435),
        id="find_discords_hotsax",
    ),
    pytest.param(
        lambda t: find_discords_brute_force(
            _FLOAT32_WINDOW_SERIES, 20, 5, znorm_threshold=t, random_state=42
        ),
        lambda res: res[0],
        (38, 3.7081951346978435),
        id="find_discords_brute_force",
    ),
    pytest.param(
        lambda t: find_discords_rra(
            _FLOAT32_RRA_SERIES, 20, 4, 4, znorm_threshold=t, num_discords=5, random_state=42
        ),
        lambda res: res[0],
        RRADiscord(rule_id=5, start=26, end=47, length=21, nn_distance=0.1669580240211608),
        id="find_discords_rra",
    ),
    pytest.param(
        lambda t: sax_by_chunking(_FLOAT32_CHUNK_SERIES, 4, 4, znorm_threshold=t),
        lambda res: res,
        "cccc",
        id="sax_by_chunking",
    ),
]


@pytest.mark.parametrize(("call", "pinned", "expected"), FLOAT32_THRESHOLD_CASES)
def test_float32_threshold_matches_double(call, pinned, expected):
    """A boundary window, span or series stays flat under ``np.float32(0.01)``, as under
    ``0.01``."""
    got = call(np.float32(0.01))
    ref = call(0.01)
    assert got == ref
    assert pinned(got) == expected
