"""Issue #67: a window longer than the series raises in sax_via_window and SAX-VSM, as it
does in RRA and HOT-SAX, instead of giving no words (``{}``, empty bags, accuracy 0.0)."""

import numpy as np
import pytest

from saxpy import saxvsm
from saxpy.sax import sax_via_window
from saxpy.saxvsm_optimize import cv_error

MESSAGE = "win_size cannot exceed the series length"
TRAIN = {"x": [np.sin(np.linspace(0, 6, 40))], "y": [np.cos(np.linspace(0, 6, 40))]}


@pytest.mark.parametrize(
    "call",
    [
        lambda: sax_via_window(np.arange(5.0), 10, 2),
        lambda: sax_via_window(np.array([]), 2, 2),
        lambda: sax_via_window(np.zeros((5, 2)), 6, 2, sax_type="repeat"),
        lambda: saxvsm.series_to_wordbag(np.arange(5.0), 10, 2),
        lambda: saxvsm.train_tfidf(TRAIN, 60, 4, 4),
        lambda: saxvsm.classification_accuracy(TRAIN, saxvsm.train_tfidf(TRAIN, 10, 4, 4), 60, 4),
        lambda: saxvsm.classify_series(TRAIN["x"][0], saxvsm.train_tfidf(TRAIN, 10, 4, 4), 60, 4),
    ],
    ids=["sax", "sax_empty", "sax_repeat", "wordbag", "train", "accuracy", "classify"],
)
def test_a_window_longer_than_the_series_raises(call):
    with pytest.raises(ValueError, match=MESSAGE):
        call()


def test_the_longest_window_is_the_series_length():
    assert dict(sax_via_window(np.arange(5.0), 5, 2, nr_strategy=None)) == {"ac": [0]}


def test_cv_error_still_penalizes_an_over_length_window():
    """DIRECT samples windows above the series length; cv_error gives them empty bags."""
    rows = np.array([np.random.default_rng(k).standard_normal(64).cumsum() for k in range(6)])
    assert cv_error(rows, ["a"] * 3 + ["b"] * 3, (100, 4, 4)) == 1.0


def test_other_errors_come_first():
    """An input that raised in 2.5.0 keeps its error: the length check comes last."""
    with pytest.raises(ValueError, match="PAA size cannot be greater than the window size"):
        sax_via_window(np.arange(5.0), 10, 20)
    with pytest.raises(ValueError, match="Must pass a multidimensional time-series"):
        sax_via_window(np.arange(5.0), 10, 2, sax_type="energy")
    with pytest.raises(ValueError, match="mindist' is undefined for SAX-REPEAT"):
        sax_via_window(np.zeros((5, 2)), 6, 2, sax_type="repeat", nr_strategy="mindist")
    with pytest.raises(ValueError, match="alphabet_size must be >= 2"):
        sax_via_window(np.arange(5.0), 10, 2, alphabet_size=1)
    with pytest.raises(ValueError, match="alphabet_size must be <= 20"):
        sax_via_window(np.arange(5.0), 10, 2, alphabet_size=25)
    with pytest.raises(TypeError):  # a window that is not an integer
        sax_via_window(np.arange(5.0), 10.0, 2)
