"""SAX-VSM classification with class norms computed once, against the code of saxpy 2.3.0.

``cosine_distance``, ``classify_series``, ``classification_accuracy`` and ``cv_error`` compute
each class's norm once per test set (``_class_sums``) instead of once per test bag, and
``cv_error`` converts each training series to its word bag once per call instead of once per
fold. The per-class code, ``cosine_measure(tfidf_to_vector(tfidf, cls), test_bag)``, is still
public and unchanged; it is the reference. Every result must have the reference's bits and
Python type, and every error its type and message. ``test_pins_cv.py`` pins ``cv_error``.
"""

import itertools
import json
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

import saxpy.saxvsm as vsm
from saxpy.saxvsm import (
    bags_to_tfidf,
    classification_accuracy,
    classify_series,
    cosine_distance,
    cosine_measure,
    cosine_similarity,
    load_ucr_data,
    manyseries_to_wordbag,
    prepare_tfidf,
    tfidf_to_vector,
    train_tfidf,
)
from saxpy.saxvsm_optimize import cv_error

CBF = Path(__file__).resolve().parent.parent / "resources" / "data" / "cbf"
WORDS = ["".join(w) for w in itertools.product("abcdef", repeat=4)]
f32, f64 = np.float32, np.float64


def reference(tfidf, test_bag):
    res = {}
    for cls in tfidf["classes"]:
        res[cls] = 1.0 - cosine_measure(tfidf_to_vector(tfidf, cls), test_bag)
    return res


def bits(value):
    if isinstance(value, dict):
        return [(k, bits(v)) for k, v in value.items()]
    return type(value).__name__, struct.pack(">d", value).hex()


def outcome(f, *args):
    try:
        return "ok", bits(f(*args))
    except Exception as e:  # the error is part of the result
        return type(e).__name__, str(e)


def outcome_and_warnings(f, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = outcome(f, *args)
    return result, [(w.category.__name__, str(w.message)) for w in caught]


def assert_same(tfidf, test_bag):
    assert outcome_and_warnings(cosine_distance, tfidf, test_bag) == outcome_and_warnings(
        reference, tfidf, test_bag
    )


def random_bag(rng, k):
    chosen = rng.choice(WORDS, k, replace=False)
    return {str(w): int(c) for w, c in zip(chosen, rng.integers(1, 40, k), strict=True)}


@pytest.mark.parametrize("scheme", ["log1p"])
@pytest.mark.parametrize("n_classes", [3])
def test_random_bags_equal_the_per_class_code(scheme, n_classes):
    rng = np.random.default_rng([1216, n_classes, scheme == "smart"])
    tfidf = bags_to_tfidf(
        {f"c{i}": random_bag(rng, int(rng.integers(3, 150))) for i in range(n_classes)},
        tf_scheme=scheme,
    )
    assert vsm._class_sums(tfidf) is not None
    for k in (0, 1, 5, 40, 120):
        assert_same(tfidf, random_bag(rng, k))
    assert_same(tfidf, {"zzzz": 4})  # no word of the vocabulary


BASE = bags_to_tfidf({"a": {"aa": 3, "bb": 1}, "b": {"bb": 2, "cc": 5}, "c": {"aa": 1, "dd": 4}})
BASE_VECTORS, BASE_CLASSES = BASE["vectors"], BASE["classes"]


def base_with(**changes):
    return {"vectors": BASE_VECTORS, "classes": BASE_CLASSES, **changes}


def mapped(f):
    return base_with(vectors={k: [f(x) for x in v] for k, v in BASE_VECTORS.items()})


def with_word(weights):
    return base_with(vectors={**BASE_VECTORS, "zz": weights})


EDGE_TFIDF = {
    "from bags_to_tfidf": BASE,
    "empty": {"vectors": {}, "classes": []},
    "negative": mapped(lambda x: -x),
    "repeated class": base_with(classes=["a", "b", "a"]),
    "short weight list": with_word([1.0]),
    "only int words": {"vectors": {1: [1.0, 0.0], 2: [0.0, 1.0]}, "classes": ["x", "y"]},
    "array classes": base_with(classes=np.array(BASE_CLASSES)),
    "np.timedelta64 label and an int": {
        "vectors": {"aaa": [f64(1e200), 0.5], "bbb": [0.0, 2.0]},
        "classes": [np.timedelta64(1, "D"), 1],
    },
    "no vectors": {"classes": BASE_CLASSES},
    "no classes": {"vectors": BASE_VECTORS},
}
EDGE_BAGS = {
    "bag": {"aa": 2, "cc": 1, "ee": 7},
    "negative count": {"aa": -3, "cc": 2},
    "an int word": {1: 2, "aa": 1},
    "list": ["aa", "cc"],
}


# (bag, tfidf): ten cells of the grid of EDGE_BAGS by EDGE_TFIDF
EDGE_CELLS = [
    ("bag", "repeated class"),
    ("bag", "short weight list"),
    ("bag", "only int words"),
    ("bag", "array classes"),
    ("bag", "np.timedelta64 label and an int"),
    ("bag", "no vectors"),
    ("bag", "no classes"),
    ("negative count", "negative"),
    ("an int word", "empty"),
    ("list", "from bags_to_tfidf"),
]


@pytest.mark.parametrize(
    "test_bag, tfidf",
    [(EDGE_BAGS[b], EDGE_TFIDF[t]) for b, t in EDGE_CELLS],
    ids=[f"{b}-{t}" for b, t in EDGE_CELLS],
)
def test_edge_inputs_equal_the_per_class_code(tfidf, test_bag):
    with np.errstate(all="ignore"):
        assert_same(tfidf, test_bag)


@pytest.mark.parametrize(
    "tfidf,test_bag",
    [
        pytest.param(
            {
                "vectors": {"aaa": [1.0, 1.0], "bbb": [f64(1e154), f64(1e-160)]},
                "classes": ["x", "y"],
            },
            {"aaa": 1, "bbb": 1},
            id="norm product overflows before a square underflows",
        ),
        pytest.param(
            {
                "vectors": {"a": [f32(1.0), f32(1e30)], "b": [f32(1e-30), f32(1.0)]},
                "classes": ["x", "y"],
            },
            {"a": 1},
            id="float32 overflow after an underflow",
        ),
    ],
)
@pytest.mark.parametrize("mode", ["raise"])
def test_the_first_floating_point_error_raised_is_the_same(tfidf, test_bag, mode):
    """Weights near the edge of the double range go through the per-class code, so the first
    operation to overflow or underflow is the one 2.3.0 reached first."""
    with np.errstate(all=mode):
        assert_same(tfidf, test_bag)


ONE_CLASS = {"vectors": {"a": [f64(1.0)], "b": [1.0]}, "classes": ["x"]}


@pytest.mark.parametrize(
    "test_bag",
    [
        {"a": 2**64, "b": 1},
        {"a": -(2**63) - 1, "b": 1},
        {"a": -(2**64), "b": 1},
        {"a": 2**63 - 1, "b": 1},
    ],
    ids=["2**64", "-(2**63)-1", "-(2**64)", "2**63-1"],
)
def test_counts_beyond_int64_keep_the_type_of_2_3_0(test_bag):
    """On NumPy 1.x, np.float64 times an int beyond int64 is a Python float."""
    assert_same(ONE_CLASS, test_bag)


class WarningStr(np.str_):
    def __eq__(self, other):
        warnings.warn("label compared", UserWarning, stacklevel=2)
        return np.str_.__eq__(self, other)

    __hash__ = np.str_.__hash__


def test_labels_of_a_numpy_subclass_take_the_per_class_code():
    tfidf = base_with(classes=[WarningStr(c) for c in BASE_CLASSES])
    assert_same(tfidf, {"aa": 2, "cc": 1})
    assert_same(tfidf, None)


def test_timedelta_labels_of_different_units_take_the_per_class_code():
    """Days and attoseconds overflow when compared; 2.3.0 compares labels only after class 0's
    arithmetic, so the error it raises first is a different one."""
    tfidf = {
        "vectors": {"aaa": [f64(1e200), 0.5]},
        "classes": [np.timedelta64(1, "D"), np.timedelta64(1, "as")],
    }
    assert_same(tfidf, None)
    assert_same(tfidf, {"aaa": 1})
    assert_same({**tfidf, "classes": [(c,) for c in tfidf["classes"]]}, {"aaa": 1})


def test_cv_error_passes_tf_scheme_on(cbf_matrix):
    data, labels = cbf_matrix
    with pytest.raises(ValueError, match="tf_scheme"):
        cv_error(data[::3], labels[::3], (60, 8, 6), tf_scheme="bogus")


@pytest.fixture(scope="module")
def cbf():
    return load_ucr_data(CBF / "CBF_TRAIN"), load_ucr_data(CBF / "CBF_TEST")


def counting(monkeypatch, module, name):
    calls = []
    original = getattr(module, name)

    def counted(*args):
        result = original(*args)
        calls.append(result)
        return result

    monkeypatch.setattr(module, name, counted)
    return calls


class StopWindow:
    """A window size whose comparisons raise StopIteration."""

    def __lt__(self, other):
        raise StopIteration

    __gt__ = __le__ = __ge__ = __lt__


def test_a_stop_iteration_from_a_conversion_is_not_turned_into_runtime_error(cbf):
    train, _ = cbf
    with pytest.raises(StopIteration):
        manyseries_to_wordbag(train["1"][:2], StopWindow(), 5, 3)


def test_class_sums_are_computed_once_per_test_set(cbf, monkeypatch):
    train, test = cbf
    tfidf = train_tfidf(train, 60, 8, 6)
    calls = counting(monkeypatch, vsm, "_class_sums")
    classification_accuracy(test, tfidf, 60, 8, 6)
    assert len(calls) == 1


class Unreadable(dict):
    def __getitem__(self, key):
        raise RuntimeError("tfidf read")


def test_errors_in_the_series_come_before_errors_in_tfidf():
    series = np.arange(50.0)
    with pytest.raises(ValueError, match="znorm_threshold"):
        classify_series(series, Unreadable(), 10, 3, 3, "exact", 0.0)
    with pytest.raises(ValueError, match="series must be finite"):
        classify_series(np.array([1.0, np.inf] * 30), Unreadable(), 10, 3, 3)
    with pytest.raises(ValueError):  # paa > win, from sax_via_window
        classification_accuracy({"a": [series]}, Unreadable(), 10, 20, 3)
    with pytest.raises(RuntimeError, match="tfidf read"):
        classify_series(series, Unreadable(), 10, 3, 3)
    assert classification_accuracy({}, Unreadable(), 10, 3, 3) == 0.0


@pytest.fixture(scope="module")
def cbf_matrix(cbf):
    train, _ = cbf
    data = np.array([s for sl in train.values() for s in sl])
    labels = np.array([label for label, sl in train.items() for _ in sl])
    return data, labels


@pytest.mark.parametrize("nfolds", [None])
def test_cv_error_warns_once_per_row(nfolds):
    """The documented difference from 2.3.0: a floating-point warning from a conversion comes
    once per row per call, not once per fold that uses the row."""
    data = np.random.default_rng(0).standard_normal((9, 40)) * 1e-160  # d * d underflows
    labels = np.array([0, 1, 2] * 3)
    with np.errstate(all="warn"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cv_error(data, labels, (10, 4, 3), nfolds=nfolds)
    underflows = [w for w in caught if "underflow" in str(w.message)]
    assert len(underflows) == len(data), [str(w.message) for w in caught]


def test_cv_error_takes_the_classes_in_order_of_first_appearance():
    """Leave-one-out on eight walks labelled c, b, a, a, a, a, a, c: a and c tie for the
    nearest on five rows, and c, which appears first, wins. With the classes sorted the
    error is 4/8."""
    data = np.random.default_rng(9).standard_normal((8, 24)).cumsum(1)
    assert cv_error(data, np.array(list("cbaaaaac")), (9, 3, 2)) == 7 / 8


# Subclasses that change what the per-class code reads; the exact type checks must send them there.
class NoContainsList(list):
    def __contains__(self, x):
        return False


class Rotated(list):
    def __getitem__(self, i):
        return list.__getitem__(self, (i + 1) % len(self))


class NoVectors(dict):
    """Raises the TypeError that _class_sums catches."""

    def __getitem__(self, k):
        if k == "vectors":
            raise TypeError("vectors read")
        return super().__getitem__(k)


@pytest.mark.parametrize(
    "tfidf,test_bag",
    [
        pytest.param(
            base_with(classes=NoContainsList(BASE_CLASSES)),
            {"aa": 2, "cc": 1},
            id="list subclass classes",
        ),
        pytest.param(
            base_with(vectors={k: Rotated(v) for k, v in BASE_VECTORS.items()}),
            {"aa": 2, "cc": 1},
            id="list subclass weights",
        ),
        pytest.param(NoVectors({"classes": []}), {"aa": 1}, id="TypeError reading vectors"),
    ],
)
def test_subclasses_and_odd_containers_take_the_per_class_code(tfidf, test_bag):
    """The fast path checks exact types, so a subclass that changes membership, items or
    indexing gets the per-class code and its result."""
    assert_same(tfidf, test_bag)


@pytest.mark.parametrize("case", ["plain", "empty", "mutated_after_prepare"])
def test_prepare_tfidf(case, cbf, monkeypatch):
    """``prepare_tfidf`` matches plain dicts bit-for-bit, leaves the source dict untouched,
    isolates itself from later edits, and avoids per-call ``_class_sums`` work."""
    import saxpy

    assert saxpy.prepare_tfidf is prepare_tfidf
    if case == "plain":
        train, test = cbf
        model = train_tfidf(train, 60, 8, 6)
        keys_before = list(model.keys())
        prep = prepare_tfidf(model)
        assert prepare_tfidf(prep) is prep
        assert list(model.keys()) == keys_before
        with pytest.raises(TypeError):
            _ = prep["classes"]
        with pytest.raises(TypeError):
            json.dumps(prep)
        calls = counting(monkeypatch, vsm, "_class_sums")
        row = test["1"][0]
        bag = vsm.series_to_wordbag(row, 60, 8, 6)
        assert bits(cosine_distance(prep, bag)) == bits(reference(model, bag))
        assert bits(cosine_similarity(prep, bag)) == bits(reference(model, bag))
        assert classify_series(row, prep, 60, 8, 6) == classify_series(row, model, 60, 8, 6)
        assert classification_accuracy(test, prep, 60, 8, 6) == 1.0
        for cls in model["classes"]:
            assert tfidf_to_vector(prep, cls) == tfidf_to_vector(model, cls)
        assert len(calls) == 1  # only the plain-model classify_series call above
    elif case == "empty":
        model = {"classes": [], "vectors": {}}
        prep = prepare_tfidf(model)
        assert cosine_distance(prep, {"aa": 1}) == {}
    else:  # mutated_after_prepare
        model = {
            "classes": ["a", "b"],
            "vectors": {"aa": [1.0, 0.0], "bb": [0.0, 1.0]},
        }
        want = bits(cosine_distance(model, {"aa": 1, "cc": 2}))
        prep = prepare_tfidf(model)
        model["vectors"]["cc"] = [0.0, 5.0]
        model["vectors"]["aa"][0] = 99.0
        model["classes"].append("c")
        assert bits(cosine_distance(prep, {"aa": 1, "cc": 2})) == want
        assert tfidf_to_vector(prep, "a") == {"aa": 1.0, "bb": 0.0}


@pytest.mark.parametrize(
    "bad_model",
    [
        pytest.param(
            {"classes": ["c1", "c2"], "vectors": {"aa": (1.0, 0.0)}},
            id="tuple_weights",
        ),
        pytest.param(
            {"classes": ["c1", "c2"], "vectors": {"aa": [float("nan"), 0.0]}},
            id="nan_weight",
        ),
        pytest.param(
            {"classes": ["c1", "c1"], "vectors": {"aa": [1.0, 0.0]}},
            id="repeated_class",
        ),
        pytest.param(
            {"classes": ["c1", "c2"], "vectors": {"aa": [f32(1.0), f32(0.0)]}},
            id="float32_weight",
        ),
        pytest.param(with_word([1.0]), id="short_weights"),
    ],
)
def test_prepare_tfidf_rejects_unpreparable_model(bad_model):
    with pytest.raises(ValueError, match=r"^tfidf cannot be prepared:"):
        prepare_tfidf(bad_model)


@pytest.mark.parametrize(
    "labels",
    [[1, 2], [np.int64(1), np.int64(2)], [np.str_("a"), np.str_("b")]],
    ids=["int", "np_int64", "np_str"],
)
def test_prepare_tfidf_takes_ordinary_labels(labels):
    model = bags_to_tfidf({labels[0]: {"aa": 2, "bb": 1}, labels[1]: {"bb": 1, "cc": 2}})
    prep = prepare_tfidf(model)
    for bag in ({"aa": 1, "cc": 3}, {"bb": 2}, {"zz": 1}):
        assert outcome(cosine_distance, prep, bag) == outcome(cosine_distance, model, bag)


@pytest.mark.parametrize("scheme", ["log1p", "smart"])
def test_trusted_class_sums_matches_class_sums(cbf, scheme):
    """``_trusted_class_sums`` matches ``_class_sums`` in bits and types on ``bags_to_tfidf``
    models and still falls back (returns ``None``) for non-plain class labels."""
    train, _ = cbf
    model = train_tfidf(train, 60, 8, 6, tf_scheme=scheme)
    got = vsm._trusted_class_sums(model)
    want = vsm._class_sums(model)
    assert got is not None and want is not None
    assert [bits(v) for v in got[0]] == [bits(v) for v in want[0]]
    assert [bits(v) for v in got[1]] == [bits(v) for v in want[1]]
    assert vsm._trusted_class_sums(base_with(classes=[WarningStr(c) for c in BASE_CLASSES])) is None
