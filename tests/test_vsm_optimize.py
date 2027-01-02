"""Tests for the DIRECT-based SAX-VSM parameter optimizer (saxpy.saxvsm_optimize).

Uses the vendored CBF dataset. The golden mirrors the jmotif-R README's
parameter-search result (DIRECT minimizes leave-out CV error on the train set, then the chosen
params classify the test set near-perfectly).
"""

import os

import numpy as np
import pytest

from saxpy.saxvsm import classification_accuracy, load_ucr_data, train_tfidf
from saxpy.saxvsm_optimize import cv_error, optimize_parameters

T = np.arange(24.0)
ROWS = [T, 2 * T + 1, T + 3, np.sin(T), np.cos(T), np.sin(T + 1)]
LABELS = ["up", "up", "up", "wave", "wave", "wave"]

# Canonical CBF copy already tracked in the repo (see test_vsm_classifier.py).
DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "resources", "data", "cbf")
CBF_TRAIN = os.path.join(DATA_DIR, "CBF_TRAIN")
CBF_TEST = os.path.join(DATA_DIR, "CBF_TEST")


def _cbf_train_matrix():
    data = load_ucr_data(CBF_TRAIN)
    X, y = [], []
    for label, series_list in data.items():
        for s in series_list:
            X.append(s)
            y.append(label)
    return np.array(X), np.array(y)


def test_cv_error_alphabet_out_of_range_returns_one():
    """Alphabet outside [2, 20] is penalized (1.0)."""
    X, y = _cbf_train_matrix()
    assert cv_error(X, y, (60, 8, 1)) == 1.0
    assert cv_error(X, y, (60, 8, 21)) == 1.0


def test_optimize_cbf_golden_accuracy():
    """GOLDEN: params chosen by DIRECT-CV on CBF train classify the test set
    near-perfectly (>= 0.99), matching the jmotif-R README's parameter-search result."""
    X, y = _cbf_train_matrix()
    res = optimize_parameters(X, y, max_iter=10, max_fun=80, nfolds=5, random_state=0)
    train = load_ucr_data(CBF_TRAIN)
    test = load_ucr_data(CBF_TEST)
    w, p, a = res["window_size"], res["paa_size"], res["alphabet_size"]
    tfidf = train_tfidf(train, w, p, a, "exact", 0.01)
    acc = classification_accuracy(test, tfidf, w, p, a, "exact", 0.01)
    assert acc >= 0.99


def test_optimize_single_class_raises():
    """A single unique label is rejected (classification undefined)."""
    X, y = _cbf_train_matrix()
    with pytest.raises(ValueError):
        optimize_parameters(X, np.array(["only"] * len(y)))


def test_cv_error_nfolds_too_small_raises():
    """nfolds < 2 is rejected."""
    X, y = _cbf_train_matrix()
    with pytest.raises(ValueError):
        cv_error(X, y, (60, 8, 6), nfolds=1)


def test_cv_error_counts_an_all_tie_as_a_miss():
    """When every class has the same cosine, the prediction is a miss (Java's rule),
    not the first class. Every series is identical, so both classes get the same words,
    bags_to_tfidf drops them all, and every class has cosine 0."""
    assert cv_error([T] * 4, ["a", "a", "b", "b"], (8, 4, 3)) == 1.0


def test_cv_error_picks_the_largest_cosine_when_distances_tie():
    """Held out, CBF row 28 goes to class 3, which has the largest cosine and the same
    distance as class 1. Picked on distances, the error is 3/6."""
    rows = np.loadtxt(CBF_TRAIN)[np.array([1, 2, 7, 5, 25, 28]) - 1]
    assert cv_error(rows[:, 1:], rows[:, 0], (120, 3, 3), nr_strategy="none") == 2 / 6


def test_optimize_picks_the_smallest_window_among_tied_minima(monkeypatch):
    """Every point gives the same error; the smallest window wins, whatever DIRECT's order."""
    import saxpy.saxvsm_optimize as opt

    points = [(40, 5, 4), (20, 5, 3), (30, 4, 5), (20, 6, 3)]

    class Result:
        nfev = len(points)

    def fake_direct(objective, **kwargs):
        for p in points:
            objective(np.array(p, dtype=float))
        return Result()

    monkeypatch.setattr(opt, "direct", fake_direct)
    monkeypatch.setattr(opt, "cv_error", lambda *a, **k: 0.25)
    X, y = _cbf_train_matrix()
    out = optimize_parameters(X, y)
    assert (out["window_size"], out["paa_size"], out["alphabet_size"]) == (20, 5, 3)


def test_cv_error_takes_a_paa_size_equal_to_the_window():
    assert cv_error(ROWS, LABELS, (8, 8, 3)) == 0.0
    assert cv_error(ROWS, LABELS, (8, 9, 3)) == 1.0  # paa > window: penalized


def test_cv_error_rounds_its_parameters():
    assert cv_error(ROWS, LABELS, (7.6, 3.6, 2.6)) == cv_error(ROWS, LABELS, (8, 4, 3)) == 0.0
    assert cv_error(ROWS, LABELS, (7, 3, 2)) == 0.5  # what truncation would give


# "error": NumPy before 1.24 stacked ragged rows into an object array with a warning
@pytest.mark.filterwarnings("error")
def test_cv_error_and_optimize_accept_series_of_different_lengths():
    """Issue #68: series of different lengths work in cv_error and optimize_parameters."""
    uneven = [
        np.arange(20.0),
        2 * np.arange(26.0) + 1,
        np.arange(22.0) + 3,
        np.sin(np.arange(24.0)),
        np.cos(np.arange(18.0)),
        np.sin(np.arange(28.0) + 1),
    ]
    assert cv_error(uneven, LABELS, (8, 4, 3)) == 0.0
    assert cv_error(uneven, LABELS, (8, 4, 3), nfolds=3, random_state=0) == 0.0
    out = optimize_parameters(uneven, LABELS, bounds=((6, 12), (2, 6), (2, 4)), max_iter=2)
    assert out["cv_error"] == 0.0


def test_cv_error_scores_a_window_at_and_one_past_the_series_length():
    assert cv_error(ROWS, LABELS, (24, 4, 3)) == 0.0  # 24 points: one word per row
    assert cv_error(ROWS, LABELS, (25, 4, 3)) == 1.0  # no word: a miss, not an error


def _short_series_set():
    t = np.arange(24.0)
    rows = [np.sin(t / 2 + k) for k in range(4)]
    rows += [t * (k + 1) / 10 + np.cos(t * 3) for k in range(4)]
    rows[0] = rows[0][:3]  # seven series of 24 points and one of 3
    labels = [1, 1, 1, 1, 2, 2, 2, 2]
    return rows, labels


@pytest.mark.parametrize(
    "n_labels, kwargs, error, message",
    [
        (7, {}, IndexError, None),
        (8, {"tf_scheme": "bogus", "nfolds": 4}, ValueError, "unknown tf_scheme"),
    ],
)
def test_cv_error_raises_before_it_scores(n_labels, kwargs, error, message):
    rows, labels = _short_series_set()
    with pytest.raises(error, match=message):
        cv_error(rows, labels[:n_labels], (12, 3, 7), **kwargs)


def test_search_skips_a_window_longer_than_the_shortest_series():
    """cv_error scores 1.0 for a window that train_tfidf rejects, so optimize_parameters does
    not pick one. Before, it scored the short series alone as a miss: 0.125 at window 12, and
    the search picked (12, 3, 7), for which training raises."""
    rows, labels = _short_series_set()
    assert cv_error(rows, labels, (12, 3, 7)) == 1.0
    # The default window bounds start at 10, so no window scores: the result says so.
    assert optimize_parameters(rows, labels)["cv_error"] == 1.0
    # Window bounds up to the long series: without the check the search picked (6, 3, 4).
    out = optimize_parameters(rows, labels, bounds=((2, 24), (1, 4), (2, 6)), max_iter=5)
    win, paa, alphabet = out["window_size"], out["paa_size"], out["alphabet_size"]
    assert win <= 3
    by_class = {1: rows[:4], 2: rows[4:]}
    tfidf = train_tfidf(by_class, win, paa, alphabet)
    assert 0.0 <= classification_accuracy(by_class, tfidf, win, paa, alphabet) <= 1.0  # no raise


def test_cv_error_takes_one_point_series():
    """Issue #69: a one-point row stays 1-D; np.squeeze made it 0-D, and IndexError."""
    assert cv_error([[1.0], [2.0], [3.0], [4.0]], [1, 1, 2, 2], [1, 1, 3]) == 1.0
