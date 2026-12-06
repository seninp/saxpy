"""NaN imputation by linear interpolation, applied before any SAX or discord work.

The rule is shared with jmotif-sax and jmotif-R, which compute it with the same
arithmetic, so the three give bit-equal values.
"""

import numpy as np


def _check_finite(x):
    """Raise ``ValueError`` naming the first ``inf`` or ``-inf`` in the array ``x``.

    The index is 0-based; a 2-D ``(time, dims)`` series gives ``(row, column)``. The
    message is shared with jmotif-sax and jmotif-R.
    """
    if x.dtype.kind != "f":
        return
    inf = np.isinf(x)
    if not inf.any():
        return
    pos = tuple(int(i) for i in np.argwhere(inf)[0])
    sign = "Inf" if x[pos] > 0 else "-Inf"
    where = pos[0] if x.ndim == 1 else pos
    raise ValueError(f"series must be finite, got {sign} at index {where}")


def interpolate_nan(series):
    """Return a copy of a 1-D series with every NaN replaced by linear interpolation.

    A NaN run between valid values at ``i0`` (before) and ``i1`` (after) gets, for each
    ``k`` in the run, ``x[i0] + (x[i1] - x[i0]) * (k - i0) / (i1 - i0)``, evaluated in
    that order in double precision. Leading NaN take the first valid value and
    trailing NaN the last. The input is not modified.

    Raises ``ValueError`` for a series that is not 1-D, that holds ``inf`` or ``-inf``
    (``series must be finite, got Inf at index N``, N 0-based, checked before any NaN),
    or that holds no valid value.

    >>> interpolate_nan([float("nan"), 1.0, float("nan"), float("nan"), 4.0, float("nan")])
    array([1., 1., 2., 3., 4., 4.])
    """
    x = np.array(series, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"interpolate_nan takes a 1-D series, got shape {x.shape}")
    _check_finite(x)
    nan = np.isnan(x)
    if not nan.any():
        return x
    valid = np.flatnonzero(~nan)
    if valid.size == 0:
        raise ValueError("Cannot interpolate NaN: the series has no valid (non-NaN) value.")

    first, last = int(valid[0]), int(valid[-1])
    x[:first] = x[first]
    x[last + 1 :] = x[last]
    # Interior runs, one Python float operation at a time so the rounding matches
    # Java and C++: ((x1 - x0) * (k - i0)) / (i1 - i0), then x0 + that.
    for i0, i1 in zip(valid[:-1].tolist(), valid[1:].tolist(), strict=True):
        if i1 - i0 == 1:
            continue
        x0 = float(x[i0])
        step = float(x[i1]) - x0
        span = float(i1 - i0)
        for k in range(i0 + 1, i1):
            x[k] = x0 + step * float(k - i0) / span
    return x


def _has_nan(x):
    return x.dtype.kind == "f" and bool(np.isnan(x).any())


def _impute(series):
    """``series`` itself when it holds no NaN, else an imputed float copy.

    Raises ``ValueError`` when the series holds ``inf`` or ``-inf`` (see
    :func:`interpolate_nan`), with or without NaN. A 1-D series is imputed with :func:`interpolate_nan`; a 2-D ``(time, dims)`` series
    one dimension (column) at a time. Any other shape is returned unchanged for the
    caller's own checks to reject. Returning the input itself when there is nothing to
    impute keeps results on valid input exactly as they were.
    """
    x = np.asarray(series)
    if x.ndim not in (1, 2):
        return series
    _check_finite(x)
    if not _has_nan(x):
        return series
    if x.ndim == 1:
        return interpolate_nan(x)
    return np.column_stack([interpolate_nan(x[:, j]) for j in range(x.shape[1])])


def _impute_each(series_list):
    """Impute each item of a collection of 1-D series (SAX-VSM data: rows of a matrix,
    or a list of series).

    Returns ``series_list`` itself when no item holds NaN (an iterator comes back as a
    list of its items), else a list in which each item with NaN is replaced by its
    imputed float copy and the others are kept. Raises ``ValueError`` for an item that
    holds ``inf`` or ``-inf``.
    """
    items = list(series_list)
    for s in items:
        _check_finite(np.asarray(s))
    has_nan = [_has_nan(np.asarray(s)) for s in items]
    if not any(has_nan):
        return items if iter(series_list) is series_list else series_list
    return [
        interpolate_nan(np.atleast_1d(np.squeeze(np.asarray(s)))) if bad else s
        for s, bad in zip(items, has_nan, strict=True)
    ]
