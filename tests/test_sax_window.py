"""Testing SAX implementation."""

import numpy as np
import pytest

from saxpy.sax import sax_via_window


def test_repeat_rejects_alphabet_larger_than_samples():
    """Regression (audit #8): SAX-REPEAT fed alphabet_size straight to KMeans
    n_clusters; when fewer SAX vectors than alphabet_size are available it
    crashed with sklearn's opaque 'n_samples should be >= n_clusters'. It must
    now raise a clear, descriptive ValueError."""
    data = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    with pytest.raises(ValueError, match="exceeds"):
        sax_via_window(
            data, win_size=2, paa_size=2, alphabet_size=5, sax_type="repeat", nr_strategy=None
        )


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_repeat_rejects_mindist():
    """Regression (audit #9): nr_strategy='mindist' assumes an ordinal alphabet,
    but SAX-REPEAT letters are KMeans cluster ids, so mindist over-collapses
    unrelated words. The combination must be rejected.

    (KMeans may emit a benign ConvergenceWarning here: SAX discretization
    collapses the multi-dim vectors to fewer distinct points than the requested
    alphabet, which is unrelated to what this test asserts.)"""
    data = [[float(i), float(i) + 0.1] for i in range(12)]
    with pytest.raises(ValueError, match="mindist"):
        sax_via_window(
            data, win_size=2, paa_size=2, alphabet_size=4, sax_type="repeat", nr_strategy="mindist"
        )

    # 'exact' and None remain valid for repeat.
    assert sax_via_window(
        data, win_size=2, paa_size=2, alphabet_size=4, sax_type="repeat", nr_strategy="exact"
    )


def test_ecg0606_window_87_matches_r_java():
    """Regression: sequential znorm+PAA must match jmotif-R/Java on near-zero PAA bins.

    NumPy pairwise summation flipped the sign of the last PAA segment (~1e-15),
    yielding ``bdac`` instead of ``bdab`` at TS index 87.
    """
    from pathlib import Path

    series = np.loadtxt(Path(__file__).resolve().parents[1] / "data" / "ecg0606_1.csv")
    sax = sax_via_window(series, win_size=100, paa_size=4, alphabet_size=4, nr_strategy="none")
    pos_to_word = {p: w for w, positions in sax.items() for p in positions}
    assert pos_to_word[87] == "bdab"


# SAX words that jmotif-sax (jMotif/SAX#45, merged as e66ecee; ts2saxViaWindow, NONE reduction)
# gives on windows whose SD is below the 0.01 threshold. saxpy gave other words on each of
# these before it returned zeros there (PY-26, CONF-25, SAX-26).
_JAVA_FLAT_WORDS = [
    # jmotif-conformance case sax_via_window_flat: window 0 constant, window 6 a ramp
    (
        [5.0] * 6 + [0.001 * i for i in range(6)],
        6,
        3,
        4,
        "0:ccc 1:cca 2:dda 3:dba 4:daa 5:dbb 6:ccc",
    ),
    ([7.7] * 40, 10, 4, 4, " ".join(f"{i}:cccc" for i in range(31))),
    ([7.7] * 40, 10, 5, 6, " ".join(f"{i}:ddddd" for i in range(31))),
    ([0.001 * i for i in range(8)], 8, 4, 4, "0:cccc"),
]


@pytest.mark.parametrize("series, win, paa, alphabet, java", _JAVA_FLAT_WORDS)
def test_flat_window_words_match_java(series, win, paa, alphabet, java):
    sax = sax_via_window(np.array(series), win, paa, alphabet, None, 0.01)
    by_index = {i: w for w, idx in sax.items() for i in idx}
    assert " ".join(f"{i}:{by_index[i]}" for i in sorted(by_index)) == java


@pytest.mark.parametrize("paa, alphabet, letter", [(4, 4, "c"), (5, 8, "e"), (4, 3, "b")])
def test_near_flat_noise_words_match_java(paa, alphabet, letter):
    """5 + 1e-4 * N(0, 1): Java gives the middle letter in all 51 windows; saxpy gave 14
    distinct words for paa 4, a 4."""
    rng = np.random.default_rng(777)
    series = 5 + 1e-4 * rng.standard_normal(60)
    sax = sax_via_window(series, 10, paa, alphabet, None, 0.01)
    assert dict(sax) == {letter * paa: list(range(51))}


def test_sax_via_window_reduces_exact_repeats_by_default():
    flat_then_ramp = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6.0])
    assert dict(sax_via_window(flat_then_ramp, 4, 2)) == {"bb": [0], "ac": [3]}


def test_repeat_words_are_reduced_under_exact():
    series = np.column_stack(
        [
            np.r_[np.zeros(8), np.arange(8.0), np.zeros(8)],
            np.r_[np.arange(8.0), np.zeros(8), np.arange(8.0)],
        ]
    )
    args = {"alphabet_size": 2, "sax_type": "repeat"}
    every = sax_via_window(series, 4, 2, nr_strategy=None, **args)
    word_at = {p: word for word, positions in every.items() for p in positions}
    firsts = [p for p in sorted(word_at) if p == 0 or word_at[p] != word_at[p - 1]]
    kept = sax_via_window(series, 4, 2, nr_strategy="exact", **args)
    assert sorted(p for positions in kept.values() for p in positions) == firsts == [0, 6, 13, 16]


def test_repeat_letters_follow_the_lexsort_order_of_the_centroids():
    """Issue #66: the lexicographically smallest centroid gets "a", the next "b", and so on.
    Here the centroids, smallest first, are clusters 2, 0, 4, 3 and 1, so window 0 (clusters
    4 and 3) is "cd"; 2.5.0 gave "bd". The words are those of the issue's reproduction."""
    series = np.random.default_rng(0).standard_normal((30, 3))
    assert dict(sax_via_window(series, 4, 2, 5, nr_strategy=None, sax_type="repeat")) == {
        "cd": [0, 23, 24],
        "ea": [1],
        "eb": [2, 6, 14, 15, 16, 25],
        "be": [3, 8, 9, 12, 19, 20],
        "ae": [4, 11],
        "ab": [5, 17],
        "da": [7],
        "dc": [10, 18, 21, 22, 26],
        "ba": [13],
    }


def test_repeat_letters_rank_the_centroids_first_coordinate_first():
    """Centroids that tie in the first coordinate rank by the second. The windows hold four
    distinct SAX vectors, so each is its own centroid whatever k-means does: (1, 1), (1, 2),
    (2, 1) and (2, 2), smallest first, get a, b, c and d. 2.5.0 gave "cb" at window 0."""
    series = np.array([[1, 2], [3, 3], [0, 0], [3, 3], [0, 1], [3, 1], [1, 3], [1, 1]], float)
    assert dict(sax_via_window(series, 4, 2, 4, nr_strategy=None, sax_type="repeat")) == {
        "da": [0],
        "cd": [1],
        "dc": [2],
        "bd": [3],
        "cb": [4],
    }
