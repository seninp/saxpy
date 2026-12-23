"""Implements PAA."""

import operator
from functools import lru_cache

import numpy as np

_SAX_TYPES = ("unidim", "independent", "energy", "repeat")


def _check_sax_type(sax_type):
    """Raise ``ValueError`` unless ``sax_type`` is one of ``_SAX_TYPES``, exactly."""
    if not (isinstance(sax_type, str) and sax_type in _SAX_TYPES):
        raise ValueError(
            "sax_type must be one of 'unidim', 'independent', 'energy' or 'repeat', "
            f"got {sax_type!r}"
        )


def _build_paa_plan(length, paa_num):
    """Where the segments of a ``length``-point series lie when ``paa_num`` does not divide it.

    Returns ``(idx, w_begin, w_end, pad)``. Segment ``i`` covers the points ``idx[i]``; its
    first point counts with weight ``w_begin[i]`` and its last with the one entry of
    ``w_end[i]`` that is not 1.0 (the overlap fraction; 1.0 for a boundary on a point).
    ``pad`` marks the entries of ``idx`` past the end of a segment shorter than the widest,
    or is ``None``. The boundaries are those of jmotif-R ``_paa2`` and Java ``TSProcessor.paa``:
    ``i * (length / paa_num)`` in double precision, the last one ``length``.
    """
    breaks = np.arange(paa_num + 1, dtype=float) * (length / paa_num)
    breaks[paa_num] = float(length)
    seg_start, seg_end = breaks[:-1], breaks[1:]

    frac_begin = np.ceil(seg_start) - seg_start
    frac_end = seg_end - np.floor(seg_end)
    full_begin = np.floor(seg_start).astype(np.intp)
    full_end = np.minimum(np.ceil(seg_end).astype(np.intp), length)
    seg_len = full_end - full_begin

    cols = np.arange(seg_len.max())
    valid = cols < seg_len[:, None]
    w_end = np.ones(valid.shape)
    w_end[np.arange(paa_num), seg_len - 1] = np.where(frac_end > 0, frac_end, 1.0)
    plan = (
        np.where(valid, full_begin[:, None] + cols, 0),
        np.where(frac_begin > 0, frac_begin, 1.0),
        w_end,
        None if valid.all() else ~valid,
    )
    for a in plan:
        if a is not None:
            a.flags.writeable = False
    return plan


# Plans of series up to 1024 points are cached, 128 at most: about 17 bytes per point each
# (up to 59 when the segments are nearly as many as the points), about 7.4 MiB together at most.
# Building a plan takes longer than applying it, so without the cache a call on a short
# series would be slower than the per-point loop it replaced.
_PLAN_CACHE_MAX_LENGTH = 1024
_cached_paa_plan = lru_cache(maxsize=128)(_build_paa_plan)


def _paa_plan(length, paa_num):
    if length <= _PLAN_CACHE_MAX_LENGTH:
        return _cached_paa_plan(length, paa_num)
    return _build_paa_plan(length, paa_num)


def _paa_rows(rows, paa_num):
    """Fractional-boundary PAA of every row of a 2-D float array, one result row per row.

    The arithmetic is that of jmotif-R ``_paa2`` and Java ``TSProcessor.paa``, done for all
    rows at once: a point that straddles a segment edge is multiplied by its overlap, each
    segment is summed left to right starting from 0.0 (``np.add.accumulate`` adds one element
    at a time, where ``np.sum`` and ``np.mean`` add in pairs), and the sum is divided by the
    points per segment. A segment mean near zero therefore has the same sign, and gets the
    same symbol, as in the C++ and Java references. The result has the bits of the per-point
    loop that saxpy 2.2.0 ran; ``tests/test_pins_fast_paths.py`` pins them.
    """
    n_rows, length = rows.shape
    if length == paa_num:
        return rows.copy()  # nothing is summed, so a -0.0 stays -0.0
    paa_num = operator.index(paa_num)

    # The per-point loop was plain Python arithmetic: NaN, Inf and subnormal values followed
    # IEEE rules with no warning, whatever the caller's np.seterr.
    with np.errstate(all="ignore"):
        if length % paa_num == 0:
            segments = rows.reshape(n_rows, paa_num, length // paa_num)
        else:
            idx, w_begin, w_end, pad = _paa_plan(length, paa_num)
            segments = rows[:, idx]
            # The begin weight first: a one-point segment (more segments than points) gets both.
            segments[:, :, 0] *= w_begin
            segments *= w_end
            if pad is not None:
                segments[:, pad] = 0.0

        # "+ 0.0" is the loop's start value: it turns a segment of -0.0 values into +0.0
        # and changes no other sum.
        res = np.add.accumulate(segments, axis=2)[:, :, -1] + 0.0
        res /= length / paa_num
    return res


def _paa2(ts, paa_num):
    """Fractional-boundary PAA of one series (jmotif-R ``_paa2`` / Java ``TSProcessor.paa``).

    One row through :func:`_paa_rows`, which explains the arithmetic.
    """
    ts = np.asarray(ts, dtype=float).ravel()
    return _paa_rows(ts[None, :], paa_num)[0]


def paa(series, paa_segment_size, sax_type="unidim"):
    """PAA implementation.

    >>> paa([1, 2, 3], 3, 'unidim')
    array([1., 2., 3.])
    >>> paa([1, 2, 3], 1, 'unidim')
    array([2.])
    >>> paa([4, 3, 8, 5], 1, 'unidim')
    array([5.])
    >>> paa([[1, 2, 3], [6, 5, 4]], 1, 'repeat')
    array([[3.5, 3.5, 3.5]])
    >>> paa([[1, 2, 3], [6, 5, 4]], 2, 'repeat')
    array([[1., 2., 3.],
           [6., 5., 4.]])

    ``'unidim'`` and ``'independent'`` take a 1-D series (or one column), ``'repeat'`` and
    ``'energy'`` a 2-D (time, dims) array; any other ``sax_type`` raises ``ValueError``.
    """
    _check_sax_type(sax_type)
    series = np.array(series)
    series_len = series.shape[0]

    # PAA reduces a series to fewer segments by averaging; reject inputs that
    # make that ill-defined instead of failing cryptically (ZeroDivisionError /
    # all-NaN) or silently up-sampling.
    if paa_segment_size < 1:
        raise ValueError("PAA segment size must be a positive integer.")
    if series_len == 0:
        raise ValueError("Cannot run PAA on an empty series.")
    if paa_segment_size > series_len:
        raise ValueError(
            "PAA segment size cannot exceed the series length; "
            "PAA reduces a series, it does not up-sample it."
        )

    if sax_type in ["repeat", "energy"]:
        if series.ndim != 2:
            raise ValueError(
                f"sax_type={sax_type!r} expects a 2-D (time, dims) series, got shape "
                f"{series.shape}."
            )
        num_dims = series.shape[1]
    else:
        num_dims = 1
        is_multidimensional = (len(series.shape) > 1) and (series.shape[1] > 1)
        if is_multidimensional:
            # A 1-D sax_type collapses to a single column, so a genuinely
            # multi-column array would silently drop every column but the first.
            # Reject it instead -- multi-dimensional input belongs to the
            # 'repeat', 'energy', or 'independent' modes.
            raise ValueError(
                f"sax_type={sax_type!r} expects a 1-D series, but got a "
                f"{series.shape[1]}-column array; use 'repeat', 'energy', or "
                "'independent' for multi-dimensional input."
            )
        series = series.reshape(series.shape[0], 1)

    res = np.zeros((num_dims, paa_segment_size))

    for dim in range(num_dims):
        res[dim] = _paa2(series[:, dim], paa_segment_size)

    if sax_type in ["repeat", "energy"]:
        return res.T
    else:
        return res.flatten()
