"""Converts a normlized timeseries to SAX symbols."""

from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans

from saxpy.alphabet import cuts_for_asize
from saxpy.impute import _impute
from saxpy.paa import paa
from saxpy.strfunc import idx2letter
from saxpy.znorm import _check_znorm_threshold, znorm

_SAX_TYPES = ("unidim", "independent", "energy", "repeat")


def _check_strategy(nr_strategy=None, sax_type="unidim"):
    """Raise ``ValueError`` unless ``nr_strategy`` is ``"exact"``, ``"mindist"``, ``"none"``
    or ``None`` and ``sax_type`` is one of ``_SAX_TYPES``. The test is exact: ``"EXACT"`` is
    not ``"exact"``."""
    if not (
        nr_strategy is None
        or (isinstance(nr_strategy, str) and nr_strategy in ("exact", "mindist", "none"))
    ):
        raise ValueError(
            f"nr_strategy must be one of 'exact', 'mindist', 'none' or None, got {nr_strategy!r}"
        )
    if not (isinstance(sax_type, str) and sax_type in _SAX_TYPES):
        raise ValueError(
            "sax_type must be one of 'unidim', 'independent', 'energy' or 'repeat', "
            f"got {sax_type!r}"
        )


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
    sax = list()

    for i in range(series.shape[0]):
        sax.append(idx2letter(_symbol_index(series[i], cuts)))

    return "".join(sax)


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
    raises ``ValueError``.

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
        # SAX-REPEAT letters are KMeans cluster ids (lexsort-ordered centroids),
        # not an ordinal alphabet, so is_mindist_zero's ord()-adjacency test is
        # meaningless and would collapse unrelated words.
        raise ValueError(
            "nr_strategy='mindist' is undefined for SAX-REPEAT: its letters are "
            "cluster ids, not an ordinal alphabet. Use 'exact' or None."
        )

    # Breakpoints.
    cuts = cuts_for_asize(alphabet_size)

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

        # Cluster indices in sorted order.
        order = np.lexsort(np.rot90(kmeans.cluster_centers_))

        # Sliding window across time dimension.
        prev_word = ""
        for i in range(series.shape[0] - win_size + 1):
            # Map cluster indices to new SAX letters.
            curr_word_list = map(
                lambda cluster_index: idx2letter(order[cluster_index]),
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
        # Sliding window across time dimension.
        prev_word = ""
        for i in range(series.shape[0] - win_size + 1):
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
