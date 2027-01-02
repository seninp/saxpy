"""Tests for the SAX-VSM convenience classifier + UCR loader.

Uses the vendored Cylinder-Bell-Funnel (CBF) dataset (the canonical jMotif demo
set, shared with jmotif-R's ``CBF.rda`` and the Java ``sax-vsm_classic`` repo).
"""

import os

import numpy as np
import pytest

from saxpy.saxvsm import (
    classification_accuracy,
    classify_manyseries,
    classify_series,
    load_ucr_data,
    train_tfidf,
)

# Canonical CBF copy already tracked in the repo (same ../-relative pattern as
# tests/test_rra.py). Avoids vendoring a second byte-identical copy under tests/.
DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "resources", "data", "cbf")
CBF_TRAIN = os.path.join(DATA_DIR, "CBF_TRAIN")
CBF_TEST = os.path.join(DATA_DIR, "CBF_TEST")

# Discretization parameters of the CBF example in saxpy's README.
WIN, PAA, ALPHA, NR, THR = 60, 8, 6, "exact", 0.01


def test_cbf_classifier_accuracy_golden():
    """Golden: SAX-VSM classifies CBF near-perfectly at the README params.

    All three jMotif impls (saxpy, jmotif-R, Java sax-vsm_classic) score 900/900
    here after the TF*IDF alignment; assert >= 0.99 to stay robust to float
    noise while catching real regressions.
    """
    train = load_ucr_data(CBF_TRAIN)
    test = load_ucr_data(CBF_TEST)
    tfidf = train_tfidf(train, WIN, PAA, ALPHA, NR, THR)
    acc = classification_accuracy(test, tfidf, WIN, PAA, ALPHA, NR, THR)
    assert acc >= 0.99


def test_accuracy_is_the_share_of_the_test_set_classified_right():
    """At window 30, PAA 4, alphabet 4 and no numerosity reduction, 773 of the 900 test
    series are classified right (saxpy 147117a)."""
    train = load_ucr_data(CBF_TRAIN)
    test = load_ucr_data(CBF_TEST)
    tfidf = train_tfidf(train, 30, 4, 4, "none", 0.01)
    assert classification_accuracy(test, tfidf, 30, 4, 4, "none", 0.01) == 773 / 900


def test_classify_series_ambiguous_is_none():
    """A non-overlapping / empty test bag yields an all-equal similarity vector,
    which the classifier reports as ambiguous (None), matching the Java
    convention of a forced misclassification rather than a dict-order winner."""
    train = load_ucr_data(CBF_TRAIN)
    tfidf = train_tfidf(train, WIN, PAA, ALPHA, NR, THR)
    # A flat (constant) series produces a single degenerate word; its bag does
    # not overlap the class vectors -> every class ties at zero similarity.
    flat = np.zeros(128)
    assert classify_series(flat, tfidf, WIN, PAA, ALPHA, NR, THR) is None


@pytest.mark.parametrize(
    "train_rows, order, strategy, test_row, expected",
    [
        ([1, 6, 4], "123", "exact", 6, None),
        ([1, 2, 6, 4], "123", "none", 1, "1"),
        ([1, 2, 6, 4], "213", "none", 1, "2"),
        ([1, 2, 6, 4], "123", "none", 21, "2"),
    ],
)
def test_cbf_cosine_ties(train_rows, order, strategy, test_row, expected):
    """CBF rows numbered from 1; ``order`` is the order of the classes in the model. Test row
    6: every class has the same cosine. Test row 1: classes 1 and 2 share the largest cosine,
    and the first in the model's order wins. Test row 21: class 2 has the largest cosine by
    one unit in the last place, and the same distance as class 1."""
    rows = np.loadtxt(CBF_TRAIN)[np.array(train_rows) - 1]
    train = {k: rows[rows[:, 0] == int(k), 1:] for k in order}
    series = np.loadtxt(CBF_TEST)[test_row - 1, 1:]
    params = (120, 3, 3, strategy)
    model = train_tfidf(train, *params)
    assert classify_series(series, model, *params) == expected
    assert classify_manyseries([series], model, *params) == [expected]
