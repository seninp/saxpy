"""Convert a normlized timeseries to SAX symbols."""

import numpy as np


def idx2letter(idx):
    """Convert a numerical index to a char."""
    if 0 <= idx < 20:
        return chr(97 + idx)
    else:
        raise ValueError("A wrong idx value supplied.")


def _idx2letters(indices):
    """The letters of an integer array of indices, as one string (a 2-D array row after row).

    Each letter is :func:`idx2letter` of its index, and an index outside 0..19 raises its error.
    """
    if indices.size and (indices.min() < 0 or indices.max() >= 20):
        raise ValueError("A wrong idx value supplied.")
    return (indices + 97).astype(np.uint8).tobytes().decode("ascii")
