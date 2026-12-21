"""cv_error on CBF_TRAIN, pinned, as saxpy 147117a gives it on NumPy 1.22.0 and 2.5.5.

The values are those of the fold loop of saxpy 2.3.0. With 4 folds the 30 rows split 8, 8,
7, 7, so the mean of the fold errors (what cv_error returns) is not the pooled error. Run
this file as a script to print the pins after a deliberate change.
"""

from pathlib import Path

import numpy as np

from saxpy.saxvsm import load_ucr_data
from saxpy.saxvsm_optimize import cv_error

CBF = Path(__file__).resolve().parent.parent / "resources" / "data" / "cbf"
# leave-one-out, 4 folds, 4 folds with tf_scheme="smart"
CV_ERRORS = (2 / 30, 0.15625, 0.1875)


def cv_errors():
    train = load_ucr_data(CBF / "CBF_TRAIN")
    data = np.array([s for sl in train.values() for s in sl])
    labels = np.array([label for label, sl in train.items() for _ in sl])
    return (
        cv_error(data, labels, (30, 4, 4)),
        cv_error(data, labels, (30, 4, 4), nfolds=4),
        cv_error(data, labels, (30, 4, 4), nfolds=4, tf_scheme="smart"),
    )


def test_cv_error_on_cbf_train():
    assert cv_errors() == CV_ERRORS


if __name__ == "__main__":
    print("CV_ERRORS =", repr(cv_errors()))
