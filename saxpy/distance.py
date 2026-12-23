"""Distance computation.

The discord searches sum squared differences one at a time, in order, and take the square root
last, as jmotif-sax ``EuclideanDistance`` and GrammarViz RRA do, so their distances have the same
bits as Java's. ``np.sum`` adds in pairs and can differ in the last bit, which is enough to change
the discord when several windows are within one ulp of each other. A multi-dimensional window is
flattened row-major: time point by time point, dimensions in order within each.
"""

import numpy as np


def euclidean(a, b):
    """Compute a Euclidean distance value, summing the squared differences left to right."""
    d = np.ravel(np.subtract(a, b))
    if d.size == 0:
        return np.float64(0.0)
    return np.sqrt(np.add.accumulate(d * d)[-1])


def squared_distances(windows, ref):
    """Squared Euclidean distance from ``ref`` to each window in ``windows``, summed left to right.

    ``windows`` has shape ``(k,) + ref.shape``; returns ``k`` values.
    """
    d = np.subtract(windows, ref).reshape(len(windows), -1)
    d *= d
    return np.add.accumulate(d, axis=1)[:, -1]


def squared_distances_t(windows_t, ref):
    """Like :func:`squared_distances`, for windows stored one per column.

    ``windows_t`` has shape ``(m, k)``: column ``j`` is window ``j`` flattened; ``ref`` has ``m``
    values. Each step adds one row of ``k`` values, so every window's sum runs left to right while
    NumPy works across windows; on long series this is faster than ``squared_distances``.
    """
    ref = np.ravel(ref)
    s = windows_t[0] - ref[0]
    s *= s
    t = np.empty_like(s)
    for i in range(1, len(ref)):
        np.subtract(windows_t[i], ref[i], out=t)
        t *= t
        s += t
    return s


def early_abandoned_euclidean(a, b, upper_limit):
    """Compute a Euclidean distance value in early abandoning fashion.

    Raises ``ValueError`` if ``a`` and ``b`` differ in length or if ``upper_limit`` is
    negative or NaN.
    """
    if len(a) != len(b):
        raise ValueError(f"a and b must have the same length, got {len(a)} and {len(b)}.")
    if not upper_limit >= 0:  # NaN too
        raise ValueError(f"upper_limit must be >= 0, got {upper_limit!r}.")
    lim = upper_limit * upper_limit
    res = 0.0
    for i in range(0, len(a)):
        res += np.dot((a[i] - b[i]), (a[i] - b[i]))
        if res > lim:
            return np.nan
    return np.sqrt(res)
