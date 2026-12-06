"""SAX-VSM inputs: series of different lengths (SXP2-F11), UCR labels (SXP2-F12) and the
k-fold seed (ruling 38)."""

import numpy as np
import pytest

from saxpy.saxvsm import bags_to_tfidf, load_ucr_data, manyseries_to_wordbag, train_tfidf
from saxpy.saxvsm_optimize import cv_error, optimize_parameters

X = np.random.default_rng(1).standard_normal(200).cumsum()


def test_train_tfidf_takes_series_of_different_lengths():
    """Before: ValueError, setting an array element with a sequence (inhomogeneous shape)."""
    data = {"a": [X[:100], X[:120]], "b": [X[50:150]]}
    bags = {label: manyseries_to_wordbag(sl, 20, 4, 4) for label, sl in data.items()}
    assert train_tfidf(data, 20, 4, 4) == bags_to_tfidf(bags)


def _write(tmp_path, labels):
    p = tmp_path / "data.txt"
    p.write_text("".join(f"{lab} 1 2 3 4\n" for lab in labels))
    return str(p)


def test_labels_are_kept_as_written(tmp_path):
    """Before, 1.5, 2 and 2.4999 were rounded to '2' and merged into one class."""
    data = load_ucr_data(_write(tmp_path, ["1.5", "2", "2.4999", "1.0000000e+000", "walk", "-3"]))
    assert sorted(data) == ["-3", "1", "1.5", "2", "2.4999", "walk"]


def test_whole_numbers_are_compared_exactly(tmp_path):
    """Before, a label went through float, so integers above 2**53 merged:
    10000000000000001 and 10000000000000000 loaded as one class."""
    labels = ["10000000000000001", "10000000000000000", "1", "1.0", "01", "+1", "1e0", "1."]
    big = "9" * 4301  # 4301 digits: over the limit, kept as written
    edge = ["1e4299", "1e4300", "-1e4300", big, "1e5000"]
    data = load_ucr_data(_write(tmp_path, labels + ["1.5", "1.50", "-0", "1e3"] + edge))
    assert {k: len(v) for k, v in data.items()} == {
        "10000000000000001": 1,
        "10000000000000000": 1,
        "1": 6,
        "1.5": 1,
        "1.50": 1,
        "0": 1,
        "1000": 1,
        "1" + "0" * 4299: 1,  # 1e4299 has 4300 digits, the most Python converts to text
        "1e4300": 1,
        "-1e4300": 1,
        big: 1,
        "1e5000": 1,
    }


@pytest.mark.parametrize("label", ["inf", "-inf", "nan", "NaN", "Infinity", "INF", "sNaN"])
def test_non_finite_label_names_the_line(tmp_path, label):
    """Before, 'inf' and '-inf' raised OverflowError without naming the line, and 'nan' or
    'NaN' loaded as a class of its own."""
    path = _write(tmp_path, ["1", "2", label])
    with pytest.raises(ValueError, match=rf"line 3: the label '{label}' is not finite$"):
        load_ucr_data(path)


def test_bad_value_names_the_line(tmp_path):
    """Before, 'could not convert string to float' without the file or line."""
    path = tmp_path / "bad.txt"
    path.write_text("1 1 2 3\n2 1 NA 3\n")
    with pytest.raises(
        ValueError, match=r"bad.txt: line 2: could not convert string to float: 'NA'$"
    ):
        load_ucr_data(path)


ROWS = np.array([np.random.default_rng(k).standard_normal(64).cumsum() for k in range(10)])
ROWS[5:] += np.sin(np.arange(64) / 3.0) * 4
LABELS = np.array(["walk"] * 5 + ["sine"] * 5)


def test_kfold_uses_one_default_seed():
    """Before, k-fold cv_error without a seed drew new folds on every call (Gun_Point,
    (20, 4, 4), 5 folds: 0.70, 0.68, 0.66, 0.64, ... in eight calls)."""
    errors = {cv_error(ROWS, LABELS, (16, 4, 4), nfolds=3) for _ in range(5)}
    assert errors == {cv_error(ROWS, LABELS, (16, 4, 4), nfolds=3, random_state=0)}


def test_optimize_parameters_k_fold_is_reproducible():
    runs = [
        optimize_parameters(ROWS, LABELS, bounds=((10, 40), (2, 8), (2, 8)), nfolds=3, max_fun=8)
        for _ in range(2)
    ]
    assert runs[0]["evaluations"] == runs[1]["evaluations"]
