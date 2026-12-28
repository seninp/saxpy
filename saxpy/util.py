"""Some helpers."""

import warnings

from saxpy.saxvsm import load_ucr_data


def read_ucr_data(fname):
    """Load a UCR dataset as a dict of labels to lists of Python float lists.

    Deprecated since 2.6.0 and due for removal in a later release. Use
    :func:`saxpy.saxvsm.load_ucr_data`, which returns each series as a NumPy
    array. Both readers now use the same label rules, so fractional labels
    such as ``1.5e+0`` and ``1.9e+0`` stay distinct.
    """
    warnings.warn(
        "read_ucr_data is deprecated since 2.6.0. Use saxpy.saxvsm.load_ucr_data instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return {label: [row.tolist() for row in rows] for label, rows in load_ucr_data(fname).items()}
