"""NaN imputation by linear interpolation, applied before any SAX or discord work.

The rule is shared with jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be released), which compute it
with the same arithmetic, so the three give bit-equal values.
"""

import numpy as np


def _as_float(series):
    """``series`` as a new float array: ``None`` becomes NaN; a string raises ``ValueError``.

    ``np.asarray(..., dtype=float)`` alone would parse ``"1.5"`` or ``"nan"``, so strings
    are rejected before the conversion.
    """
    x = np.asarray(series)
    if x.dtype.kind in "USO":
        # as objects, so a list mixing numbers and a string names the string, not a number
        # that asarray turned into text
        objects = np.asarray(series, dtype=object)
        for i, v in enumerate(objects.flat):
            if isinstance(v, str | bytes):
                pos = np.unravel_index(i, objects.shape)
                where = int(pos[0]) if objects.ndim == 1 else tuple(int(j) for j in pos)
                raise ValueError(f"series must be numeric, got {v!r} at index {where}")
    return x.astype(float)


def _check_finite(x):
    """Raise ``ValueError`` naming the first ``inf`` or ``-inf`` in the array ``x``.

    The index is 0-based; a 2-D ``(time, dims)`` series gives ``(row, column)``. The
    message is shared with jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be released).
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

    ``None`` counts as NaN. Raises ``ValueError`` for a series that holds a string, that is
    not 1-D, that holds ``inf`` or ``-inf``
    (``series must be finite, got Inf at index N``, N 0-based, checked before any NaN),
    or that holds no valid value. A gap whose interpolation overflows, such as
    ``[1.7e308, nan, -1.7e308]``, raises the same message for the first filled position
    that is not finite (``got -Inf at index 1``).

    >>> interpolate_nan([float("nan"), 1.0, float("nan"), float("nan"), 4.0, float("nan")])
    array([1., 1., 2., 3., 4., 4.])
    """
    x = _as_float(series)
    if x.ndim != 1:
        raise ValueError(f"interpolate_nan takes a 1-D series, got shape {x.shape}")
    _check_finite(x)
    x = _fill_nan(x)
    _check_finite(x)
    return x


def _fill_nan(x):
    """Fill the NaN of the finite 1-D float array ``x`` in place and return it.

    The arithmetic of :func:`interpolate_nan`. A fill can overflow to ``inf`` or ``-inf``
    (``[1.7e308, nan, -1.7e308]``); the caller rejects that with :func:`_check_finite`,
    which then names the filled position, since every input value is finite.
    """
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
    """``series`` as a new float array, with NaN imputed.

    ``None`` counts as NaN. A string raises ``ValueError``, and so does ``inf`` or
    ``-inf`` (see :func:`interpolate_nan`), with or without NaN. A 1-D series is imputed
    with :func:`interpolate_nan`; a 2-D ``(time, dims)`` series one dimension (column) at
    a time. Any other shape is returned as a float array for the caller's own checks.
    """
    x = _as_float(series)
    if x.ndim not in (1, 2):
        return x
    _check_finite(x)
    if not _has_nan(x):
        return x
    if x.ndim == 1:
        x = _fill_nan(x)
    else:
        x = np.column_stack([_fill_nan(x[:, j]) for j in range(x.shape[1])])
    _check_finite(x)
    return x


def _impute_each(series_list):
    """Impute each item of a collection of 1-D series (SAX-VSM data: rows of a matrix,
    or a list of series, which may differ in length).

    Returns a list with one float array per item, NaN imputed. ``None`` counts as NaN; a
    string, ``inf`` or ``-inf`` in an item raises ``ValueError``.
    """
    items = [_as_float(s) for s in series_list]
    for x in items:
        _check_finite(x)
    return [interpolate_nan(np.atleast_1d(np.squeeze(x))) if _has_nan(x) else x for x in items]
