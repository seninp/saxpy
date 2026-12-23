"""Tests for the SAX-VSM convenience classifier + UCR loader.

Uses the vendored Cylinder-Bell-Funnel (CBF) dataset (the canonical jMotif demo
set, shared with jmotif-R's ``CBF.rda`` and the Java ``sax-vsm_classic`` repo).
"""

import os

import numpy as np

from saxpy.saxvsm import (
    classification_accuracy,
    classify_series,
    load_ucr_data,
    train_tfidf,
)

# Canonical CBF copy already tracked in the repo (same ../-relative pattern as
# tests/test_rra.py). Avoids vendoring a second byte-identical copy under tests/.
DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "resources", "data", "cbf")
CBF_TRAIN = os.path.join(DATA_DIR, "CBF_TRAIN")
CBF_TEST = os.path.join(DATA_DIR, "CBF_TEST")

# Discretization parameters from the jmotif-R README §5.0 CBF walkthrough.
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
