"""Converts a normlized timeseries to SAX symbols."""

import math
import numbers
import operator
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans

from saxpy.alphabet import cuts_for_asize
from saxpy.impute import _impute
from saxpy.paa import _check_sax_type, _paa_rows, paa
from saxpy.strfunc import _idx2letters, idx2letter
from saxpy.znorm import _check_znorm_threshold, _znorm_rows, znorm

# Values converted at a time by _row_words. Each temporary of the conversion is
# this many doubles (256 KiB); larger blocks are no faster and use more memory.
_BLOCK_VALUES = 1 << 15


def _check_strategy(nr_strategy=None, sax_type="unidim"):
    """Raise ``ValueError`` unless ``nr_strategy`` is ``"exact"``, ``"mindist"``, ``"none"``
    or ``None`` and ``sax_type`` is one of ``saxpy.paa._SAX_TYPES``. The test is exact:
    ``"EXACT"`` is not ``"exact"``."""
    if not (
        nr_strategy is None
        or (isinstance(nr_strategy, str) and nr_strategy in ("exact", "mindist", "none"))
    ):
        raise ValueError(
            f"nr_strategy must be one of 'exact', 'mindist', 'none' or None, got {nr_strategy!r}"
        )
    _check_sax_type(sax_type)


def _symbol_index(num, cuts):
    """Map a value to its alphabet index given the breakpoint array ``cuts``.

    ``cuts`` starts with ``-inf`` and has one entry per symbol, so the canonical
    SAX assignment (Lin et al. 2003) is the largest index ``i`` with
    ``cuts[i] <= num`` -- i.e. a value sitting exactly on a breakpoint belongs to
    the symbol *above* it. ``searchsorted(side='right') - 1`` computes exactly
    that and is symmetric across zero, unlike the old sign-based inward walk.
    """
    return int(np.searchsorted(cuts, num, side="right") - 1)


# For SAX-REPEAT.
def get_sax_list(series, cuts):
    """
    >>> get_sax_list([[1, 2, -3], [4, 9, -2], [5, 7, -8], [0, 3, -1], [-1, -2, -10]], cuts_for_asize(3))
    [[2, 2, 0], [2, 2, 0], [2, 2, 0], [1, 2, 0], [0, 0, 0]]
    """

    series = np.array(series)
    multidim_sax_list = []

    for i in range(series.shape[0]):
        multidim_sax = []

        for j in range(series.shape[1]):
            num = series[i][j]
            multidim_sax.append(_symbol_index(num, cuts))

        multidim_sax_list.append(multidim_sax)

    return multidim_sax_list


def ts_to_string(series, cuts):
    """A straightforward num-to-string conversion.

    >>> ts_to_string([-1, 0, 1], cuts_for_asize(3))
    'abc'

    >>> ts_to_string([1, -1, 1], cuts_for_asize(3))
    'cac'
    """

    series = np.array(series)
    if series.ndim == 1 and series.size and series.dtype.kind in "biuf":
        cut_values = np.asarray(cuts)
        if (
            cut_values.ndim == 1
            and cut_values.dtype.kind == "f"
            and (cut_values[1:] >= cut_values[:-1]).all()
        ):
            # One lookup for the whole series; each index is _symbol_index of its value.
            return _idx2letters(np.searchsorted(cut_values, series, side="right") - 1)

    # Any other input takes the per-value loop, with its results and its errors: an empty
    # series (its cuts are never read), a column vector, objects in the series or the cuts,
    # and cuts that are not a sorted 1-D array
    # (for unsorted cuts, or a NaN among them, NumPy 1.x finds other positions when it
    # searches for many values in one call).
    sax = list()

    for i in range(series.shape[0]):
        sax.append(idx2letter(_symbol_index(series[i], cuts)))

    return "".join(sax)


def _is_int(value):
    """True for a Python or NumPy integer; ``True`` and ``False`` are not integers here."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _row_words(rows, paa_size, cuts, znorm_threshold):
    """Yield the SAX word of every ``rows[i]``, first one first.

    ``rows[i]`` is one row of values or, in a 3-D array, several. A row's word is
    ``ts_to_string(paa(znorm(row)))``, letter for letter: :func:`saxpy.znorm._znorm_rows` and
    :func:`saxpy.paa._paa_rows` do the arithmetic of ``znorm`` and ``paa`` on many rows at
    once. Several rows give their words joined. About ``_BLOCK_VALUES`` values are converted
    at a time, so the memory used does not grow with the array. ``cuts`` are those of
    ``cuts_for_asize``, ``paa_size`` is a Python int and ``znorm_threshold`` a ``float``.
    """
    length = rows.shape[-1]
    rows_each = math.prod(rows.shape[1:-1])
    block = max(1, _BLOCK_VALUES // (rows_each * length))
    step = rows_each * paa_size
    for start in range(0, len(rows), block):
        zn = _znorm_rows(rows[start : start + block].reshape(-1, length), znorm_threshold)
        paa_rep = _paa_rows(zn, paa_size)
        text = _idx2letters(np.searchsorted(cuts, paa_rep, side="right") - 1)
        for k in range(0, len(text), step):
            yield text[k : k + step]


def _all_window_words(series, win_size, paa_size, cuts, znorm_threshold, sax_type):
    """An iterator over the word of every window, first window first, or ``None``.

    The words are those of the per-window code of :func:`sax_via_window`, computed for all
    windows together: ``"unidim"`` converts the windows of a 1-D series, ``"independent"``
    the windows of every dimension, joining their words, and ``"energy"`` converts each time
    point (its values across the dimensions) once and joins the words of the points in a
    window. ``None`` means the per-window code must do the work and raise its errors:
    ``"repeat"``, a 2-D series in ``"unidim"``, a series without dimensions, and sizes that
    are not integers or do not fit. ``znorm_threshold`` is a ``float``: :func:`sax_via_window`
    converts it once, and has already raised for a PAA size above the window and for a 1-D
    series in the multi-dimensional modes.
    """
    if not (
        _is_int(win_size)
        and _is_int(paa_size)
        and 1 <= win_size <= series.shape[0]
        and paa_size >= 1
    ):
        return None
    # Python ints: NumPy's narrow integers (np.int8, np.int16) overflow in the arithmetic below.
    win_size, paa_size = operator.index(win_size), operator.index(paa_size)

    if (sax_type == "unidim" and series.ndim == 1) or (
        sax_type == "independent" and series.shape[1]
    ):
        # windows[i] is window i of a 1-D series, or window i of every dimension in turn
        windows = np.lib.stride_tricks.sliding_window_view(series, win_size, axis=0)
        return _row_words(windows, paa_size, cuts, znorm_threshold)
    if sax_type == "energy" and paa_size <= series.shape[1]:
        # a time point has one word, whichever window it is in
        points = list(_row_words(series, paa_size, cuts, znorm_threshold))
        return ("".join(points[i : i + win_size]) for i in range(len(points) - win_size + 1))
    return None


def is_mindist_zero(a, b):
    """Check mindist."""
    if len(a) != len(b):
        return False
    for i in range(0, len(b)):
        if abs(ord(a[i]) - ord(b[i])) > 1:
            return False
    return True


def sax_by_chunking(series, paa_size, alphabet_size=3, znorm_threshold=0.01):
    """Simple chunking conversion implementation.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``.
    """
    _check_znorm_threshold(znorm_threshold)
    znorm_threshold = float(znorm_threshold)
    series = _impute(series)
    paa_rep = paa(znorm(series, znorm_threshold), paa_size)
    cuts = cuts_for_asize(alphabet_size)
    return ts_to_string(paa_rep, cuts)


def sax_via_window(
    series,
    win_size,
    paa_size,
    alphabet_size=3,
    nr_strategy="exact",
    znorm_threshold=0.01,
    sax_type="unidim",
):
    """Simple via window conversion implementation.

    ``nr_strategy`` is ``"exact"`` (drop a window whose word equals the previous kept
    word), ``"mindist"`` (drop it when its letters are each within one of the previous
    word's) or ``"none"`` / ``None`` (keep every window). ``sax_type`` is ``"unidim"``,
    ``"independent"``, ``"energy"`` or ``"repeat"``; the last three take a 2-D
    ``(time, dims)`` series. Any other value raises ``ValueError``.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``. So does a boolean ``win_size`` or an integer ``win_size`` below 1
    (``win_size must be a positive integer.``), or an integer ``win_size`` (NumPy integers and
    0-d integer arrays included) above the series length (its first dimension), as in RRA and
    HOT-SAX; for every valid window an empty series raises the length error.

    # SAX-ENERGY
    >>> sax_via_window([[1, 2, 3], [4, 5, 6]], win_size=1, paa_size=3, sax_type='energy', nr_strategy=None)['abc']
    [0, 1]

    >>> sax_via_window([[1, 2, 3, 4], [4, 5, 6, 7]], win_size=1, paa_size=4, sax_type='energy', nr_strategy=None)['aacc']
    [0, 1]

    >>> sax_via_window([[1, 2, 3, 4], [4, 5, 6, 7]], win_size=2, paa_size=4, sax_type='energy', nr_strategy=None)['aaccaacc']
    [0]

    # SAX-REPEAT
    >>> sax_via_window([[1, 2, 3], [4, 5, 6], [7, 8, 9]], win_size=2, paa_size=2, sax_type='repeat', nr_strategy=None)['ac']
    [0, 1]

    >>> sax_via_window([[1, 2, 3], [4, 5, 6], [7, 8, 9]], win_size=1, paa_size=1, sax_type='repeat', nr_strategy=None)['a']
    [0, 1, 2]

    # SAX-INDEPENDENT
    >>> sax_via_window([[1, 2, 3, 4], [4, 5, 6, 7]], win_size=2, paa_size=2, sax_type='independent', nr_strategy=None)['acacacac']
    [0]

    >>> sax_via_window([[1, 2], [4, 5], [7, 8]], win_size=2, paa_size=2, sax_type='independent', nr_strategy=None)['acac']
    [0, 1]

    >>> sax_via_window([[1, 2], [4, 8], [7, 5]], win_size=2, paa_size=2, sax_type='independent', nr_strategy=None)['acac']
    [0]

    >>> sax_via_window([[1, 2], [4, 8], [7, 5]], win_size=2, paa_size=2, sax_type='independent', nr_strategy=None)['acca']
    [1]

    """
    _check_znorm_threshold(znorm_threshold)
    znorm_threshold = float(znorm_threshold)
    _check_strategy(nr_strategy, sax_type)

    # Convert to a float array, NaN imputed (a 2-D series one dimension at a time).
    series = _impute(series)

    # Check on dimensions.
    if len(series.shape) > 2:
        raise ValueError(
            "Please reshape time-series to stack dimensions along the 2nd dimension, so that the array shape is a 2-tuple."
        )

    # PAA size is the length of the PAA sequence.
    if sax_type != "energy" and paa_size > win_size:
        raise ValueError("PAA size cannot be greater than the window size.")

    if sax_type == "energy" and len(series.shape) == 1:
        raise ValueError("Must pass a multidimensional time-series to SAX-ENERGY.")
    if sax_type in ("independent", "repeat") and len(series.shape) == 1:
        raise ValueError(f"Must pass a multidimensional time-series to SAX-{sax_type.upper()}.")

    if sax_type == "repeat" and nr_strategy == "mindist":
        # SAX-REPEAT letters rank the KMeans centroids lexicographically; they are not
        # an ordinal alphabet, so is_mindist_zero's ord()-adjacency test is
        # meaningless and would collapse unrelated words.
        raise ValueError(
            "nr_strategy='mindist' is undefined for SAX-REPEAT: its letters are "
            "cluster ids, not an ordinal alphabet. Use 'exact' or None."
        )

    # Breakpoints.
    cuts = cuts_for_asize(alphabet_size)

    # A boolean window (Python bool, NumPy bool or 0-d boolean array) is an error; any other
    # window becomes a Python int (operator.index; a non-integer raises its TypeError), so the
    # arithmetic below is Python's for every NumPy integer type. A window below 1 is an error;
    # SAX-ENERGY skips the PAA test above and would otherwise return words for it. The messages
    # are those of saxpy.discord._check_win_size. The checks stand after the argument checks
    # above and before every error raised below.
    if np.asarray(win_size).dtype == np.bool_:
        raise ValueError("win_size must be a positive integer.")
    win_size = operator.index(win_size)
    if win_size < 1:
        raise ValueError("win_size must be a positive integer.")
    if win_size > series.shape[0]:
        raise ValueError("win_size cannot exceed the series length.")

    # Dictionary mapping SAX words to indices.
    sax = defaultdict(list)

    if sax_type == "repeat":
        # Maps indices to multi-dimensional SAX words.
        multidim_sax_dict = []

        # List of all the multi-dimensional SAX words.
        multidim_sax_list = []

        # Sliding window across time dimension.
        for i in range(series.shape[0] - win_size + 1):
            # Subsection starting at this index.
            sub_section = series[i : i + win_size]

            # Z-normalized subsection. A one-point window keeps its raw values here:
            # 'repeat' clusters the per-dimension vectors with k-means, and zeroing every
            # one-point window would give k-means identical vectors (one word, a
            # ConvergenceWarning). jmotif-sax and jmotif-R have no 'repeat' mode.
            if win_size == 1:
                zn = sub_section
            else:
                zn = znorm(sub_section, znorm_threshold)

            # PAA representation of subsection.
            paa_rep = paa(zn, paa_size, "repeat")

            # SAX representation of subsection, but in terms of multi-dimensional vectors.
            multidim_sax = get_sax_list(paa_rep, cuts)

            # Update data-structures.
            multidim_sax_dict.append(multidim_sax)
            multidim_sax_list.extend(multidim_sax)

        # Cluster with k-means++. KMeans needs at least alphabet_size samples;
        # surface that as a clear error rather than sklearn's opaque
        # "n_samples should be >= n_clusters".
        if len(multidim_sax_list) < alphabet_size:
            raise ValueError(
                f"alphabet_size={alphabet_size} exceeds the {len(multidim_sax_list)} "
                "multi-dimensional SAX vectors available to cluster; reduce "
                "alphabet_size, widen the window, or provide more data."
            )
        # n_init=1, one k-means++ run, is what scikit-learn's default "auto" means since 1.4;
        # set explicitly, older releases (default 10 runs) also run once. That does not make
        # their words equal: scikit-learn 1.4.0 and earlier give other words for the
        # sax_via_window doctest, which is why the dependency floor is scikit-learn>=1.4.2.
        kmeans = KMeans(n_clusters=alphabet_size, n_init=1, random_state=0).fit(multidim_sax_list)

        # Each cluster's rank among the centroids sorted lexicographically, first coordinate
        # first: the smallest centroid's cluster gets letter a.
        order = np.lexsort(np.rot90(kmeans.cluster_centers_))
        rank = np.argsort(order)

        # Sliding window across time dimension.
        prev_word = ""
        for i in range(series.shape[0] - win_size + 1):
            # Map cluster indices to new SAX letters.
            curr_word_list = map(
                lambda cluster_index: idx2letter(rank[cluster_index]),
                kmeans.predict(multidim_sax_dict[i]),
            )
            curr_word = "".join(curr_word_list)

            if "" != prev_word:
                if "exact" == nr_strategy and prev_word == curr_word:
                    continue
                elif "mindist" == nr_strategy and is_mindist_zero(prev_word, curr_word):
                    continue

            prev_word = curr_word

            sax[curr_word].append(i)

    else:
        # All windows are converted together where they can be; the words are those of the
        # per-window code below, which handles every other input and raises its errors.
        fast_words = _all_window_words(series, win_size, paa_size, cuts, znorm_threshold, sax_type)

        # Sliding window across time dimension.
        prev_word = ""
        for i in range(series.shape[0] - win_size + 1):
            if fast_words is not None:
                curr_word = next(fast_words)
            else:
                # Subsection starting at this index.
                sub_section = series[i : i + win_size]

                if sax_type == "energy":
                    curr_word = ""
                    for energy_dist in sub_section:
                        # Normalize energy distribution.
                        energy_zn = znorm(energy_dist, znorm_threshold)

                        # PAA representation of energy distribution.
                        paa_rep = paa(energy_zn, paa_size, "unidim")

                        # SAX representation of the energy distribution.
                        energy_word = ts_to_string(paa_rep, cuts)

                        # Add to current word.
                        curr_word += energy_word

                elif sax_type == "independent":
                    curr_word = ""
                    for dim in range(sub_section.shape[1]):
                        # Obtain the subsequence restricted to one dimension.
                        one_dimension_sub_section = sub_section[:, dim]

                        # Z-normalized subsection. A one-point window has SD 0, so it
                        # becomes 0 and gets the middle letter, as in jmotif-sax.
                        zn = znorm(one_dimension_sub_section, znorm_threshold)

                        # PAA representation of subsection.
                        paa_rep = paa(zn, paa_size, "unidim")

                        # Get the SAX word - just a unidimensional SAX.
                        one_dim_word = ts_to_string(paa_rep, cuts)

                        # Add this dimensions' representation to the overall SAX word.
                        curr_word += one_dim_word

                else:
                    # Z-normalized subsection. A one-point window has SD 0, so it
                    # becomes 0 and gets the middle letter, as in jmotif-sax.
                    zn = znorm(sub_section, znorm_threshold)

                    # PAA representation of subsection.
                    paa_rep = paa(zn, paa_size, sax_type)

                    # SAX representation of subsection.
                    curr_word = ts_to_string(paa_rep, cuts)

            if "" != prev_word:
                if "exact" == nr_strategy and prev_word == curr_word:
                    continue
                elif "mindist" == nr_strategy and is_mindist_zero(prev_word, curr_word):
                    continue

            prev_word = curr_word

            sax[curr_word].append(i)

    return sax
