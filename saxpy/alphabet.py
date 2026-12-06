"""Implements Alphabet cuts."""

from functools import cache

import numpy as np
from scipy.stats import norm  # already depend on scipy

# the largest alphabet: SAX letters run from a to t (saxpy.strfunc.idx2letter)
_MAX_ALPHABET_SIZE = 20


@cache
def _cuts(a_size):
    probs = np.arange(1, a_size) / a_size
    cuts = norm.ppf(probs)
    return np.concatenate(([-np.inf], cuts))


def cuts_for_asize(a_size: int) -> np.ndarray:
    """Generate the Gaussian breakpoints for an alphabet of the given size.

    The returned array is prefixed with ``-inf`` and has ``a_size`` entries. It is a
    new array on every call, so changing it does not affect later conversions.
    ``a_size`` must be a whole number from 2 to 20 (the letters ``a`` to ``t``).

    >>> cuts_for_asize(2)
    array([-inf,   0.])
    >>> cuts_for_asize(3)
    array([      -inf, -0.4307273,  0.4307273])
    >>> len(cuts_for_asize(5))
    5
    """
    if a_size < 2:
        raise ValueError("alphabet_size must be >= 2")
    if a_size > _MAX_ALPHABET_SIZE:
        raise ValueError(f"alphabet_size must be <= {_MAX_ALPHABET_SIZE}, got {a_size}")
    if a_size != int(a_size):
        raise ValueError(f"alphabet_size must be a whole number, got {a_size}")
    return _cuts(int(a_size)).copy()
