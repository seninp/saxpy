"""``classify_manyseries``: per-series labels matching the loop over ``classify_series``."""

from pathlib import Path

import numpy as np
import pytest

import saxpy
import saxpy.saxvsm as vsm
from saxpy.saxvsm import (
    classification_accuracy,
    classify_manyseries,
    classify_series,
    load_ucr_data,
    prepare_tfidf,
    train_tfidf,
)

DATA = Path(__file__).resolve().parent.parent / "resources" / "data"
CBF = DATA / "cbf"
GUN_POINT = DATA / "Gun_Point"


def _counting(monkeypatch, module, name):
    calls = []
    original = getattr(module, name)

    def counted(*args):
        result = original(*args)
        calls.append(result)
        return result

    monkeypatch.setattr(module, name, counted)
    return calls


def _typed(values):
    return [(type(v), v) for v in values]


def _outcome(fn):
    try:
        return "ok", fn()
    except Exception as exc:
        return type(exc).__name__, str(exc)


@pytest.fixture(scope="module")
def cbf_model_and_rows():
    train = load_ucr_data(CBF / "CBF_TRAIN")
    tfidf = train_tfidf(train, 60, 8, 6, "exact", 0.01)
    rows = np.loadtxt(CBF / "CBF_TEST")
    return tfidf, rows[:, 1:]


def test_exported_from_package():
    assert saxpy.classify_manyseries is classify_manyseries


@pytest.mark.parametrize(
    "stem, given, written",
    [
        pytest.param(CBF / "CBF", (60, 8, 6, "exact", 0.01), (60, 8, 6, "exact", 0.01), id="cbf"),
        pytest.param(
            GUN_POINT / "Gun_Point",
            (40, 8, 4, "exact", 0.01),
            (40, 8, 4, "exact", 0.01),
            id="gun_point",
        ),
        pytest.param(CBF / "CBF", (30, 4), (30, 4, 3, "exact", 0.01), id="cbf_defaults"),
        pytest.param(CBF / "CBF", (30, 4, 4, "none", 1.0), (30, 4, 4, "none", 1.0), id="cbf_none"),
    ],
)
def test_matches_loop(stem, given, written, monkeypatch):
    """``classify_manyseries`` takes ``given``; the model and the loop take ``written``, the same
    values with the defaults written out."""
    tfidf = train_tfidf(load_ucr_data(f"{stem}_TRAIN"), *written)
    series_list = list(np.loadtxt(f"{stem}_TEST")[:, 1:])
    want = [classify_series(s, tfidf, *written) for s in series_list]
    calls = _counting(monkeypatch, vsm, "_class_sums")
    got = classify_manyseries(series_list, tfidf, *given)
    assert type(got) is list
    assert _typed(got) == _typed(want)
    assert len(calls) == 1


def test_tie_returns_none(cbf_model_and_rows):
    tfidf, rows = cbf_model_and_rows
    flat = np.zeros(128)
    series_list = [rows[0], flat, rows[1]]
    got = classify_manyseries(series_list, tfidf, 60, 8, 6, "exact", 0.01)
    want = [classify_series(s, tfidf, 60, 8, 6, "exact", 0.01) for s in series_list]
    assert got[1] is None
    assert _typed(got) == _typed(want)


def test_prepared_model(cbf_model_and_rows, monkeypatch):
    tfidf, rows = cbf_model_and_rows
    prep = prepare_tfidf(tfidf)
    sample = [row for row in rows[:30]]
    want = [classify_series(s, tfidf, 60, 8, 6, "exact", 0.01) for s in sample]
    calls = _counting(monkeypatch, vsm, "_class_sums")
    got = classify_manyseries(sample, prep, 60, 8, 6, "exact", 0.01)
    assert _typed(got) == _typed(want)
    assert len(calls) == 0


def test_2d_array_empty_and_one_point(cbf_model_and_rows):
    tfidf, rows = cbf_model_and_rows
    sub = rows[:20]
    assert sub.ndim == 2
    want = [classify_series(s, tfidf, 60, 8, 6, "exact", 0.01) for s in sub]
    got = classify_manyseries(sub, tfidf, 60, 8, 6, "exact", 0.01)
    assert type(got) is list
    assert _typed(got) == _typed(want)

    assert classify_manyseries([], tfidf, 60, 8, 6, "exact", 0.01) == []
    assert classify_manyseries(np.empty((0, 128)), tfidf, 60, 8, 6, "exact", 0.01) == []

    tiny_model = {"vectors": {"c": [1.0, 0.0]}, "classes": ["x", "y"]}
    assert classify_manyseries([[5.0]], tiny_model, 1, 1, 4) == ["x"]


@pytest.mark.parametrize(
    "names, model",
    [
        pytest.param(("good", "inf"), None, id="inf_series"),
        pytest.param(("good", "nan"), None, id="all_nan_series"),
        pytest.param(("good", "short"), None, id="short_series"),
        pytest.param(("short", "inf"), None, id="short_before_inf"),
        pytest.param(("good", "inf"), {}, id="model_error_before_second_inf"),
    ],
)
def test_errors_match_loop(names, model, cbf_model_and_rows):
    """``model`` None is the CBF model; ``{}`` fails when the first series is scored."""
    tfidf, rows = cbf_model_and_rows
    series = {
        "good": rows[0],
        "inf": np.array([1.0, np.inf] * 64),
        "nan": np.full(128, np.nan),
        "short": np.arange(10.0),
    }
    series_list = [series[name] for name in names]
    model = tfidf if model is None else model
    params = (60, 8, 6, "exact", 0.01)
    got = _outcome(lambda: classify_manyseries(series_list, model, *params))
    want = _outcome(lambda: [classify_series(s, model, *params) for s in series_list])
    assert got[0] != "ok"
    assert got == want


def test_cbf_cross_port_pin():
    """Cross-port pin shared with jmotif-R (CBF, win=60, paa=6, alpha=6, exact, thr=0.01)."""
    train = load_ucr_data(CBF / "CBF_TRAIN")
    tfidf = train_tfidf(train, 60, 6, 6, "exact", 0.01)
    rows = np.loadtxt(CBF / "CBF_TEST")
    truth = [str(int(v)) for v in rows[:, 0]]
    preds = classify_manyseries(rows[:, 1:], tfidf, 60, 6, 6, "exact", 0.01)
    assert len(preds) == 900
    assert sum(p == t for p, t in zip(preds, truth, strict=True)) == 900
    assert ",".join(preds[:30]) == "2,2,1,2,2,3,1,3,2,3,2,1,3,2,2,3,3,2,2,1,2,2,2,1,2,3,3,3,1,3"


def test_accuracy_with_numpy_integer_labels_is_a_float():
    """With ``np.int64`` class labels ``classification_accuracy`` returns a ``float``, 142 of
    150 as before it shared the loop of ``classify_manyseries``."""
    train = {np.int64(k): v for k, v in load_ucr_data(GUN_POINT / "Gun_Point_TRAIN").items()}
    test = {np.int64(k): v for k, v in load_ucr_data(GUN_POINT / "Gun_Point_TEST").items()}
    tfidf = train_tfidf(train, 40, 8, 4, "exact", 0.01)
    acc = classification_accuracy(test, tfidf, 40, 8, 4, "exact", 0.01)
    assert type(acc) is float
    assert acc == 142 / 150


def test_accuracy_of_no_series_is_a_float(cbf_model_and_rows):
    tfidf, _ = cbf_model_and_rows
    acc = classification_accuracy({}, tfidf, 60, 8, 6, "exact", 0.01)
    assert type(acc) is float
    assert acc == 0.0


def test_accuracy_of_one_row_arrays_is_that_of_the_flat_series(cbf_model_and_rows):
    """A series given as a 1-by-n array (``X[i : i + 1]``) is classified as its flat row."""
    tfidf, rows = cbf_model_and_rows
    truth = [str(int(v)) for v in np.loadtxt(CBF / "CBF_TEST")[:, 0]]
    flat, one_row = {}, {}
    for i, label in enumerate(truth[:60]):
        flat.setdefault(label, []).append(rows[i])
        one_row.setdefault(label, []).append(rows[i : i + 1])
    want = classification_accuracy(flat, tfidf, 60, 8, 6, "exact", 0.01)
    assert classification_accuracy(one_row, tfidf, 60, 8, 6, "exact", 0.01) == want
