"""SAX-VSM classification with class norms computed once, against the code of saxpy 2.3.0.

``cosine_distance``, ``classify_series``, ``classification_accuracy`` and ``cv_error`` compute
each class's norm once per test set (``_class_sums``) instead of once per test bag, and
``cv_error`` converts each training series to its word bag once per call instead of once per
fold. The per-class code, ``cosine_measure(tfidf_to_vector(tfidf, cls), test_bag)``, is still
public and unchanged, and the 2.3.0 fold loop is rebuilt below from public functions; they are
the reference. Every result must have the reference's bits and Python type, and every error its
type and message.
"""

import itertools
import math
import struct
import warnings
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

import saxpy.saxvsm as vsm
import saxpy.saxvsm_optimize as opt
from saxpy.saxvsm import (
    bags_to_tfidf,
    classification_accuracy,
    classify_series,
    cosine_distance,
    cosine_measure,
    load_ucr_data,
    manyseries_to_wordbag,
    series_to_wordbag,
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


@pytest.mark.parametrize("scheme", ["log1p", "smart"])
@pytest.mark.parametrize("n_classes", [2, 3, 7])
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
    "every word in every class": bags_to_tfidf({"a": {"x": 1}, "b": {"x": 2}}),
    "empty": {"vectors": {}, "classes": []},
    "no words": {"vectors": {}, "classes": ["a", "b"]},
    "python floats": mapped(float),
    "np.float64": mapped(f64),
    "np.float32": mapped(f32),
    "ints": mapped(lambda x: int(10 * x)),
    "negative": mapped(lambda x: -x),
    "negative zero": mapped(lambda x: -0.0 if x == 0 else x),
    "inf": with_word([math.inf, 0.0, 0.0]),
    "nan": with_word([math.nan, 0.0, 0.0]),
    "-inf and nan": {"vectors": {"a": [-math.inf], "b": [math.nan]}, "classes": ["x"]},
    "square overflows": with_word([1e300, 0.0, 0.0]),
    "subnormal": with_word([5e-324, 1e-300, 0.0]),
    "int past 2**53": {
        "vectors": {"a": [2**53, 1], "b": [1, 0], "b2": [1, 0], "c": [0.0, 1.0]},
        "classes": ["x", "y"],
    },
    "float32 then float64": {
        "vectors": {"a": [f32(0.1), f64(1)], "b": [f32(0.2), f64(1)], "c": [f64(0.7), f64(0)]},
        "classes": ["x", "y"],
    },
    "Decimal": with_word([Decimal("0.5"), 0.0, 0.0]),
    "repeated class": base_with(classes=["a", "b", "a"]),
    "short weight list": with_word([1.0]),
    "long weight list": with_word([1.0, 0.0, 0.0, 9.0]),
    "tuple weights": base_with(vectors={k: tuple(v) for k, v in BASE_VECTORS.items()}),
    "array weights": base_with(vectors={k: np.array(v) for k, v in BASE_VECTORS.items()}),
    "an int word": base_with(vectors={**BASE_VECTORS, 7: [1.0, 0.0, 0.0]}),
    "only int words": {"vectors": {1: [1.0, 0.0], 2: [0.0, 1.0]}, "classes": ["x", "y"]},
    "unhashable class": base_with(classes=[["a"], "b", "c"]),
    "tuple classes": base_with(classes=tuple(BASE_CLASSES)),
    "array classes": base_with(classes=np.array(BASE_CLASSES)),
    "dict_keys classes": base_with(classes=dict.fromkeys(BASE_CLASSES).keys()),
    "np.str_ classes": base_with(classes=[np.str_(c) for c in BASE_CLASSES]),
    "np.float32 label equal to a float": {
        "vectors": {"aaa": [1.0, 0.5], "bbb": [0.0, 2.0]},
        "classes": [np.float32(0.1), 0.1],
    },
    "np.float64 label equal to an int": {
        "vectors": {"aaa": [1.0, 0.5], "bbb": [0.0, 2.0]},
        "classes": [np.float64(2**53), 2**53 + 1],
    },
    "np.float64 label and a huge int": {
        "vectors": {"aaa": [f64(1e200), 0.5], "bbb": [0.0, 2.0]},
        "classes": [np.float64(1.0), 10**400],
    },
    "np.timedelta64 label and an int": {
        "vectors": {"aaa": [f64(1e200), 0.5], "bbb": [0.0, 2.0]},
        "classes": [np.timedelta64(1, "D"), 1],
    },
    "np.int64 labels": base_with(classes=[np.int64(i) for i in range(3)]),
    "no vectors": {"classes": BASE_CLASSES},
    "no vectors, no classes listed": {"classes": []},
    "no classes": {"vectors": BASE_VECTORS},
}
EDGE_BAGS = {
    "bag": {"aa": 2, "cc": 1, "ee": 7},
    "empty": {},
    "unknown words only": {"qq": 2},
    "zero counts": {"aa": 0, "bb": 0},
    "negative count": {"aa": -3, "cc": 2},
    "count 2**64": {"aa": 2**64, "bb": 1},
    "huge int": {"aa": 10**200, "cc": 1},
    "float counts": {"aa": 2.0, "cc": 1.5},
    "numpy int on an unknown word": {"aa": 1, "qq": np.int64(1)},
    "inf on an unknown word": {"aa": 1, "qq": math.inf},
    "bool counts": {"aa": True, "cc": False},
    "an int word": {1: 2, "aa": 1},
    "only int words": {1: 2},
    "Counter": Counter({"aa": 2, "cc": 1}),
    "list": ["aa", "cc"],
    "None": None,
}


@pytest.mark.parametrize("tfidf", EDGE_TFIDF.values(), ids=EDGE_TFIDF.keys())
@pytest.mark.parametrize("test_bag", EDGE_BAGS.values(), ids=EDGE_BAGS.keys())
def test_edge_inputs_equal_the_per_class_code(tfidf, test_bag):
    with np.errstate(all="ignore"):
        assert_same(tfidf, test_bag)


@pytest.mark.parametrize(
    "tfidf,test_bag",
    [
        pytest.param(
            {
                "vectors": {"a": [f64(1.0), f64(1e300)], "b": [f64(1e-300), f64(1.0)]},
                "classes": ["x", "y"],
            },
            {"a": 1},
            id="square overflows after an underflow",
        ),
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
                "vectors": {"aaa": [1.0, f64(1e-200)], "bbb": [Decimal("0.5"), 1.0]},
                "classes": ["x", "y"],
            },
            {"aaa": 1},
            id="Decimal TypeError before an underflow",
        ),
        pytest.param(
            {"vectors": {f"w{i:03}": [f64(1e154), 1.0] for i in range(200)}, "classes": ["x", "y"]},
            {"w000": 1},
            id="sum of squares overflows",
        ),
        pytest.param(
            {
                "vectors": {"a": [f64(1e154), f64(1e154)], "b": [0.0, f64(1e154)]},
                "classes": ["x", "y"],
            },
            {"a": 2},
            id="norm product overflows before a sum of squares",
        ),
        pytest.param(
            {
                "vectors": {"a": [f32(1.0), f32(1e30)], "b": [f32(1e-30), f32(1.0)]},
                "classes": ["x", "y"],
            },
            {"a": 1},
            id="float32 overflow after an underflow",
        ),
        pytest.param(
            {
                "vectors": {"aaa": [1.0, f64(1e-155)], "bbb": [Decimal("0.5"), 1.0]},
                "classes": ["x", "y"],
            },
            {"aaa": 1},
            id="Decimal after a square that underflows near the bound",
        ),
    ],
)
@pytest.mark.parametrize("mode", ["raise", "warn"])
def test_the_first_floating_point_error_is_the_same(tfidf, test_bag, mode):
    """Weights near the edge of the double range go through the per-class code, so the first
    operation to overflow or underflow is the one 2.3.0 reached first, and the warnings are
    the same."""
    with np.errstate(all=mode):
        assert_same(tfidf, test_bag)


FAST = [
    "from bags_to_tfidf",
    "every word in every class",
    "no words",
    "python floats",
    "np.float64",
    "negative",
    "negative zero",
    "np.str_ classes",
    "np.int64 labels",
]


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


def test_count_squares_that_round_as_floats_are_summed_as_ints():
    tfidf = {"vectors": {"aa": [1.0, 0.5], "cc": [0.5, 1.0]}, "classes": ["x", "y"]}
    assert_same(tfidf, {"aa": 1099511909558, "cc": 1099511760120})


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


def test_merged_bags_keep_the_order_of_first_appearance(cbf):
    train, _ = cbf
    rows = train["1"][:4]
    expected = {}
    for row in rows:
        for word in series_to_wordbag(np.squeeze(np.asarray(row)), 30, 4, 4):
            expected.setdefault(word, None)
    assert list(manyseries_to_wordbag(rows, 30, 4, 4)) == list(expected)


def test_cv_error_passes_tf_scheme_on(cbf_matrix):
    data, labels = cbf_matrix
    with pytest.raises(ValueError, match="tf_scheme"):
        cv_error(data[::3], labels[::3], (60, 8, 6), tf_scheme="bogus")


@pytest.mark.parametrize("name", FAST)
def test_plain_inputs_take_the_fast_path(name, monkeypatch):
    def not_called(*args):
        raise AssertionError("per-class code called")

    monkeypatch.setattr(vsm, "cosine_measure", not_called)
    cosine_distance(EDGE_TFIDF[name], EDGE_BAGS["bag"])


@pytest.fixture(scope="module")
def cbf():
    return load_ucr_data(CBF / "CBF_TRAIN"), load_ucr_data(CBF / "CBF_TEST")


def reference_label(series, tfidf, params):
    distances = reference(tfidf, series_to_wordbag(series, *params))
    if len(set(distances.values())) <= 1:
        return None
    return min(distances, key=lambda c: distances[c])


@pytest.mark.parametrize("params", [(60, 8, 6, "exact", 0.01), (30, 4, 4, "none", 0.01)])
def test_classification_equals_the_per_class_code(cbf, params):
    train, test = cbf
    tfidf = train_tfidf(train, *params)
    for s in [np.squeeze(np.asarray(s)) for sl in test.values() for s in sl][::15]:
        assert classify_series(s, tfidf, *params) == reference_label(s, tfidf, params)
        bag = series_to_wordbag(s, *params)
        assert bits(cosine_distance(tfidf, bag)) == bits(reference(tfidf, bag))
    right = [
        reference_label(np.squeeze(np.asarray(s)), tfidf, params) == label
        for label, sl in test.items()
        for s in sl
    ]
    assert classification_accuracy(test, tfidf, *params) == sum(right) / len(right)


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


def cv_error_2_3_0(data, labels, params, nfolds):
    """The fold loop of saxpy 2.3.0: every row converted in every fold, per-class cosine."""
    sax = (*params, "exact", 0.01)
    classes = list(dict.fromkeys(labels.tolist()))
    wrong, errors = 0, []
    for test_idx in opt._make_folds(len(data), nfolds, 0):
        train_idx = np.flatnonzero(~np.isin(np.arange(len(data)), test_idx))
        bags = {}
        for cls in classes:  # 2.3.0's manyseries_to_wordbag, merge loop included
            merged = {}
            for row in data[train_idx[labels[train_idx] == cls]]:
                for k, v in series_to_wordbag(np.squeeze(np.asarray(row)), *sax).items():
                    if k in merged:
                        merged[k] += v
                    else:
                        merged[k] = v
            bags[cls] = merged
        tfidf = bags_to_tfidf(bags)
        fold_wrong = 0
        for i in test_idx:
            d = reference(tfidf, series_to_wordbag(data[i], *sax))
            predicted = None if len(set(d.values())) <= 1 else min(d, key=lambda c: d[c])
            if predicted != labels[i]:  # as 2.3.0 counts: an int, whatever the labels
                fold_wrong += 1
        wrong += fold_wrong
        errors.append(fold_wrong / len(test_idx))
    return wrong / len(data) if nfolds is None else float(np.mean(errors))


@pytest.fixture(scope="module")
def cbf_matrix(cbf):
    train, _ = cbf
    data = np.array([s for sl in train.values() for s in sl])
    labels = np.array([label for label, sl in train.items() for _ in sl])
    return data, labels


@pytest.mark.parametrize("nfolds", [None, 5])
@pytest.mark.parametrize("params", [(60, 8, 6), (30, 4, 4), (100, 6, 5)])
def test_cv_error_equals_the_2_3_0_fold_loop(cbf_matrix, nfolds, params):
    data, labels = cbf_matrix
    got = cv_error(data, labels, params, nfolds=nfolds)
    assert bits(got) == bits(cv_error_2_3_0(data, labels, params, nfolds))


@pytest.mark.parametrize("nfolds", [None, 5])
def test_cv_error_converts_each_row_once_and_sums_once_per_fold(cbf_matrix, monkeypatch, nfolds):
    data, labels = cbf_matrix
    bags = counting(monkeypatch, opt, "series_to_wordbag")
    sums = counting(monkeypatch, opt, "_class_sums")
    cv_error(data, labels, (60, 8, 6), nfolds=nfolds)
    assert len(bags) == len(data)
    assert len(sums) == (len(data) if nfolds is None else nfolds)
    assert all(s is not None for s in sums)  # the fast path ran in every fold


def first_conversions_2_3_0(n, labels, nfolds):
    """Row indices in the order 2.3.0's fold loop first converts them."""
    classes = list(dict.fromkeys(labels.tolist()))
    first = {}
    for test_idx in opt._make_folds(n, nfolds, 0):
        train_idx = np.flatnonzero(~np.isin(np.arange(n), test_idx))
        for cls in classes:
            for r in train_idx[labels[train_idx] == cls]:
                first.setdefault(int(r))
        for i in test_idx:
            first.setdefault(int(i))
    return list(first)


@pytest.mark.parametrize("nfolds", [None, 5])
def test_cv_error_converts_rows_in_the_order_of_2_3_0(cbf_matrix, monkeypatch, nfolds):
    """Each call converts each row once, where 2.3.0 first converted it, so an error in a row
    is raised at the same point; a second call converts every row again."""
    data, labels = cbf_matrix
    index = {row.tobytes(): i for i, row in enumerate(data)}
    seen = []

    def recording(series, *args):
        seen.append(index[np.asarray(series).tobytes()])
        return series_to_wordbag(series, *args)

    monkeypatch.setattr(opt, "series_to_wordbag", recording)
    cv_error(data, labels, (60, 8, 6), nfolds=nfolds)
    cv_error(data, labels, (60, 8, 6), nfolds=nfolds)
    once = first_conversions_2_3_0(len(data), labels, nfolds)
    assert seen == once + once


@pytest.mark.parametrize("nfolds", [None, 3])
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


# Subclasses that change what the per-class code reads; the exact type checks must send them there.
class NoContainsList(list):
    def __contains__(self, x):
        return False


class NoContainsDict(dict):
    def __contains__(self, x):
        return False


class FirstItem(dict):
    def items(self):
        return list(super().items())[:1]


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
            base_with(vectors=FirstItem(BASE_VECTORS)),
            {"aa": 2, "cc": 1, "dd": 1},
            id="dict subclass vectors",
        ),
        pytest.param(
            base_with(vectors={k: Rotated(v) for k, v in BASE_VECTORS.items()}),
            {"aa": 2, "cc": 1},
            id="list subclass weights",
        ),
        pytest.param(BASE, NoContainsDict({"aa": 2, "cc": 1}), id="dict subclass bag"),
        pytest.param(NoVectors({"classes": []}), {"aa": 1}, id="TypeError reading vectors"),
    ],
)
def test_subclasses_and_odd_containers_take_the_per_class_code(tfidf, test_bag):
    """The fast path checks exact types, so a subclass that changes membership, items or
    indexing gets the per-class code and its result."""
    assert_same(tfidf, test_bag)


def test_cv_error_with_labels_that_compare_equal_across_types(cbf_matrix):
    """``labels == cls`` is not symmetric for np.float32(0.1) and 0.1; the rows each class
    gets, and the weights it is read with, must be those of 2.3.0."""
    data, labels = cbf_matrix
    mixed = np.array([{"1": np.float32(0.1), "2": 0.1, "3": 3}[x] for x in labels], dtype=object)
    for nfolds in (None, 4):
        got = cv_error(data, mixed, (60, 6, 4), nfolds=nfolds)
        assert bits(got) == bits(cv_error_2_3_0(data, mixed, (60, 6, 4), nfolds))
