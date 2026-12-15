"""Implements znorm."""

import math

import numpy as np


def _check_znorm_threshold(znorm_threshold):
    """Raise ValueError unless ``znorm_threshold`` is finite and > 0.

    At 0 or below a flat window (SD 0) passes the ``sd >= threshold`` test and is
    divided by zero, giving NaN; a NaN threshold fails every test, and ``inf`` is
    reached by no window, so both would turn every window into zeros. Every rejected
    value gets the same message, as in jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be
    released). Every public function that takes a threshold calls this before any work.
    The per-window loops call :func:`znorm`, which checks again: about 50 ns against 6 us
    for a 100-point window.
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

    :func:`_znorm_rows` repeats this arithmetic for many windows at once; change the two
    together (``tests/test_fast_paths.py`` compares their bits).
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


def _znorm_rows(rows, znorm_threshold):
    """Z-normalize every row of a 2-D float array with :func:`_znorm_univariate`'s arithmetic.

    Row ``i`` of the result has the bits of ``_znorm_univariate(rows[i], znorm_threshold)``:
    the mean and both sums of the standard deviation are accumulated left to right along
    each row, and a row whose standard deviation is below the threshold, or NaN, becomes
    zeros. It is a second copy of that arithmetic because one Python call per window was
    most of the cost of ``sax_via_window``. ``znorm_threshold`` must be a ``float``, so that
    it compares with the standard deviations as it does there, and is not checked: the
    caller, :func:`saxpy.sax.sax_via_window`, has.
    """
    n = rows.shape[1]
    # _znorm_univariate does the mean, the variance and the square root in Python floats,
    # which never raise or warn. Under a caller's np.seterr the same holds here: those steps
    # ignore every floating-point condition, and the other steps the three that it ignores.
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        row_sum = np.add.accumulate(rows, axis=1)[:, -1]
        with np.errstate(all="ignore"):
            mu = row_sum / n
        d = rows - mu[:, None]
        sq_sum = np.add.accumulate(d * d, axis=1)[:, -1]
        d_sum = np.add.accumulate(d, axis=1)[:, -1]
        with np.errstate(all="ignore"):
            var = (sq_sum - d_sum * d_sum / n) / n
            var[var < 0.0] = 0.0
            sd = np.sqrt(var)

        # Divide only the rows above the threshold: _znorm_univariate returns zeros for a flat
        # window without dividing it, so a division there must not warn either.
        keep = (sd >= znorm_threshold)[:, None]
        np.divide(d, sd[:, None], out=d, where=keep)
        d[~keep[:, 0]] = 0.0
    return d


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
    if series.ndim > 2:
        raise ValueError(
            f"znorm takes a 1-D series or a 2-D (time, dims) array, got shape {series.shape}"
        )
    is_multidimensional = (len(series.shape) > 1) and (series.shape[1] > 1)
    if not is_multidimensional:
        out = _znorm_univariate(series, znorm_threshold)
        if series.ndim == 2 and series.shape[1] == 1:
            out = out.reshape(-1, 1)
        return out

    # Each dimension is z-normalized on its own, with the univariate arithmetic.
    return np.column_stack(
        [_znorm_univariate(series[:, j], znorm_threshold) for j in range(series.shape[1])]
    )
