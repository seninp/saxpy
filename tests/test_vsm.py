"""Testing SAX implementation."""

import math

import numpy as np

import saxpy
from saxpy.saxvsm import (
    bags_to_tfidf,
    class_for_bag,
    classification_accuracy,
    cosine_measure,
    cosine_similarity,
    manyseries_to_wordbag,
    series_to_wordbag,
    tfidf_to_vector,
    train_tfidf,
)


def test_vsm():
    """Test TF*IDF"""
    bag1 = {"this": 10, "is": 1, "a": 2, "sample": 1}
    bag2 = {"this": 10, "is": 1, "another": 2, "example": 3}
    bags = {"bag1": bag1, "bag2": bag2}

    res = bags_to_tfidf(bags)

    example = np.log(1.0 + 3.0) * np.log(2.0 / 1.0)
    bag2_idx = res["classes"].index("bag2")
    assert res["vectors"]["example"][bag2_idx] == example

    a = np.log(1.0 + 2.0) * np.log(2.0 / 1.0)
    bag1_idx = res["classes"].index("bag1")
    assert res["vectors"]["a"][bag1_idx] == a


def test_cosine_measure_zero_norm():
    """Regression (audit #1): cosine_measure divided by sqrt(sumxx * sumyy) with
    no zero guard, so a non-overlapping test bag (or an all-zero class vector)
    raised ZeroDivisionError and aborted the whole classification. A zero norm
    must now yield cosine 0.0 (-> distance 1.0 under the 1 - cosine convention).
    """
    # No shared words -> sumxy == 0 and one norm is zero.
    assert cosine_measure({"a": 1.0}, {"b": 2.0}) == 0.0

    # Realistic path: bags_to_tfidf dismisses a word present in every class,
    # leaving class "c1" with an all-zero weight vector. cosine_similarity must
    # not crash and must report maximum distance (1.0) for that class.
    bags = {"c1": {"shared": 5}, "c2": {"shared": 5, "only2": 5}}
    tfidf = bags_to_tfidf(bags)
    sim = cosine_similarity(tfidf, {"only2": 3})
    assert sim["c1"] == 1.0


def test_tfidf_to_vector_unknown_label():
    """Regression (audit #20): tfidf_to_vector returned a dict for a known class
    but a [] sentinel for an unknown label, which then crashed cosine_measure's
    `.keys()` access with AttributeError. An unknown label must return an empty
    weight vector (dict) that cosine_measure treats as zero similarity."""
    tfidf = {"classes": ["A", "B"], "vectors": {"abc": [0.5, 0.0]}}

    assert tfidf_to_vector(tfidf, "A") == {"abc": 0.5}

    missing = tfidf_to_vector(tfidf, "NOPE")
    assert missing == {}
    # The empty vector must flow through cosine_measure rather than crash.
    assert cosine_measure(missing, {"abc": 1}) == 0.0


def test_train_tfidf_passes_tf_scheme_on():
    t = np.arange(24.0)
    data = {"up": [t, 2 * t + 1], "wave": [np.sin(t), np.cos(t)]}  # "aacc": twice in "up" only
    weight = {
        s: train_tfidf(data, 8, 4, 3, tf_scheme=s)["vectors"]["aacc"] for s in ("log1p", "smart")
    }
    assert weight["log1p"] == [math.log(3) * math.log(2), 0.0]
    assert weight["smart"] == [(1 + math.log(2)) * math.log(2), 0.0]


def test_a_word_in_every_class_is_dropped():
    assert list(bags_to_tfidf({"a": {"x": 1, "y": 2}, "b": {"x": 2}})["vectors"]) == ["y"]


def test_one_point_series_work_in_saxvsm_batch_functions():
    """Issue #69: a one-point series stays 1-D; np.squeeze made it 0-D, and IndexError."""
    assert manyseries_to_wordbag([[5.0]], win_size=1, paa_size=1) == series_to_wordbag(
        [5.0], win_size=1, paa_size=1
    )
    tfidf = {"vectors": {"c": [1.0, 0.0]}, "classes": ["x", "y"]}  # [5.0] is "c" at alphabet 4
    assert classification_accuracy({"x": [[5.0]]}, tfidf, 1, 1, 4) == 1.0


def test_class_for_bag_export_and_tie_order():
    """``class_for_bag`` is exported at top level and breaks ties in mapping order."""
    assert saxpy.class_for_bag is class_for_bag
    assert "class_for_bag" in saxpy.__all__
    assert class_for_bag({"c": 0.8, "b": 0.2, "a": 0.2}) == "b"
    assert class_for_bag({"c": 0.8, "a": 0.2, "b": 0.2}) == "a"
