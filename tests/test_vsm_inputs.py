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


@pytest.mark.parametrize("label", ["inf", "-inf", "nan"])
def test_non_finite_label_names_the_line(tmp_path, label):
    """Before, 'inf' raised OverflowError and 'nan' ValueError, neither naming the line."""
    path = _write(tmp_path, ["1", "2", label])
    with pytest.raises(ValueError, match=rf"line 3: the label '{label}' is not finite$"):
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
