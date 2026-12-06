"""Implements znorm."""

import math

import numpy as np


def _check_znorm_threshold(znorm_threshold):
    """Raise ValueError unless ``znorm_threshold`` is finite and > 0.

    At 0 or below a flat window (SD 0) passes the ``sd >= threshold`` test and is
    divided by zero, giving NaN; a NaN threshold fails every test, and ``inf`` is
    reached by no window, so both would turn every window into zeros. Every rejected
    value gets the same message, as in jmotif-sax and jmotif-R. Every public function that takes a threshold
    calls this before any work. The per-window loops call :func:`znorm`, which
    checks again: about 50 ns against 6 us for a 100-point window.
    """
    if not (0 < znorm_threshold < math.inf):
        raise ValueError(f"znorm_threshold must be finite and > 0, got {znorm_threshold}")


def _znorm_univariate(series, znorm_threshold):
    """Z-normalize a 1-D series with the arithmetic of jmotif-sax ``TSProcessor.znorm``.

    Does not check ``znorm_threshold``: its callers (:func:`znorm` and RRA's
    ``_fast_znorm``, reached only from :func:`saxpy.rra.find_discords_rra`) have.

    The mean and the sums are accumulated left to right, as in Java and jmotif-R.
    NumPy's ``mean`` / ``var`` use pairwise summation; on z-normalized windows whose
    last PAA segment mean is ~0 that can flip the sign at machine epsilon and change
    the SAX symbol (see ecg0606 index 87, w=100, paa=4, a=4).

    The standard deviation uses the corrected two-pass formula
    ``var = (sum(d**2) - sum(d)**2 / n) / n`` with ``d = x - mean``, clamped at 0. The
    ``sum(d)**2 / n`` term removes the rounding error of the mean, so a constant window
    at a large offset (1e13 and above) has SD 0 instead of rounding residue.
    """
    x = np.asarray(series, dtype=float).ravel()
    n = x.size
    if n == 0:
        raise ValueError("Cannot z-normalize an empty series.")

    # np.add.accumulate adds left to right, one element at a time, so its last entry is
    # the sequential sum (np.sum would add pairwise). NaN and Inf follow IEEE arithmetic
    # without warnings, as in Java.
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        mu = float(np.add.accumulate(x)[-1]) / n
        d = x - mu
        sq_sum = float(np.add.accumulate(d * d)[-1])
        d_sum = float(np.add.accumulate(d)[-1])
        var = (sq_sum - d_sum * d_sum / n) / n
        if var < 0.0:
            var = 0.0
        sd = math.sqrt(var)

        # Below the threshold the window is flat: return zeros, as jmotif-sax does. A NaN
        # SD (from a NaN or infinite value) fails the test and also gives zeros.
        if not (sd >= znorm_threshold):
            return np.zeros(n, dtype=float)
        return d / sd


def znorm(series, znorm_threshold=0.01):
    """Znorm implementation.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``.

    >>> print(['{:0.2f}'.format(x) for x in znorm([1, 2, 3])])
    ['-1.22', '0.00', '1.22']
    >>> print(['{:0.2f}'.format(x) for x in znorm([3, 2, 1])])
    ['1.22', '0.00', '-1.22']
    >>> print(['{:0.2f}'.format(x) for x in znorm([1, 2])])
    ['-1.00', '1.00']

    A series whose standard deviation is below ``znorm_threshold`` becomes zeros:

    >>> znorm([5.0, 5.0, 5.0])
    array([0., 0., 0.])
    >>> znorm([5.0, 5.001, 5.002])
    array([0., 0., 0.])
    >>> print(['{:0.2f}'.format(x) for x in np.sum(znorm([[1, 2, 3], [6, 5, 4]]), axis=0)])
    ['0.00', '0.00', '0.00']
    >>> znorm([[1, 2, 3], [6, 5, 4]])
    array([[-1., -1., -1.],
           [ 1.,  1.,  1.]])
    """
    _check_znorm_threshold(znorm_threshold)

    series = np.array(series)
    original_series_shape = series.shape
    is_multidimensional = (len(series.shape) > 1) and (series.shape[1] > 1)
    if not is_multidimensional:
        out = _znorm_univariate(series, znorm_threshold)
        if len(original_series_shape) > 1 and original_series_shape[1] == 1:
            out = out.reshape(-1, 1)
        assert out.shape == original_series_shape
        return out

    # Each dimension is z-normalized on its own, with the univariate arithmetic.
    out = np.column_stack(
        [_znorm_univariate(series[:, j], znorm_threshold) for j in range(series.shape[1])]
    )

    # Check on shape returned.
    assert out.shape == original_series_shape

    return out
