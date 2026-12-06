"""Testing SAX implementation."""

import numpy as np
import pytest

from saxpy.sax import sax_via_window


def test_via_window():
    """Test SAX via window."""
    dat = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.270340178359072,
            -0.367828308500142,
            0.666980581124872,
            1.87088147328446,
            2.14548907684624,
            -0.480859313143032,
            -0.72911654245842,
            -0.490308602315934,
            -0.66152028906509,
            -0.221049033806403,
            0.367003418871239,
            0.631073992586373,
            0.0487728723414486,
            0.762655178750436,
            0.78574757843331,
            0.338239686422963,
            0.784206454089066,
            -2.14265084073625,
            2.11325193044223,
            0.186018356196443,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.519132472499234,
            -2.604783141655,
            -0.244519550114012,
            -1.6570790528784,
            3.34184602886343,
            2.10361226260999,
            1.9796808733979,
            -0.822247322003058,
            1.06850578033292,
            -0.678811824405992,
            0.804225748913681,
            0.57363964388698,
            0.437113583759113,
            0.437208643628268,
            0.989892093383503,
            1.76545983424176,
            0.119483882364649,
            -0.222311941138971,
            -0.74669456611669,
            -0.0663660879732063,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    )

    sax_none = sax_via_window(
        dat, win_size=6, paa_size=3, alphabet_size=3, nr_strategy=None, znorm_threshold=0.01
    )

    elements_num = 0
    for key in sax_none:
        elements_num += len(sax_none[key])
    assert len(dat) - 6 + 1 == elements_num

    cca = sax_none["cca"]
    assert np.array_equal(np.array(cca), np.array([0, 1]))

    sax_exact = sax_via_window(dat, 6, 3, 3, "exact", 0.01)
    cca = sax_exact["cca"]
    assert np.array_equal(np.array(cca), np.array([0]))

    sax_mindist = sax_via_window(dat, 6, 3, 3, "mindist", 0.01)
    cca = sax_mindist["cca"]
    bbc = sax_mindist["bbc"]
    assert np.array_equal(np.array(cca), np.array([0]))
    assert np.array_equal(np.array(bbc), np.array([2]))


def test_win_size_one_gives_middle_letter_unidim():
    """A one-point window has SD 0, so it z-normalizes to 0 and gets the middle letter,
    as in jmotif-sax and jmotif-R. saxpy skipped z-normalization at win_size 1 before
    and gave 'd d a c c d' here."""
    dat = np.array([3.0, 2.0, -1.0, 0.5, 0.2, 2.5])
    sax = sax_via_window(dat, win_size=1, paa_size=1, alphabet_size=4, nr_strategy=None)
    assert dict(sax) == {"c": list(range(6))}


def test_win_size_one_gives_middle_letter_independent():
    """The 'independent' mode follows the same rule in each dimension."""
    dat = np.array([[1.0, -2.0], [5.0, 3.0], [-4.0, 8.0]])
    sax = sax_via_window(
        dat, win_size=1, paa_size=1, alphabet_size=3, sax_type="independent", nr_strategy=None
    )
    assert dict(sax) == {"bb": [0, 1, 2]}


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


def test_inf_is_rejected():
    """Ruling 24: a series holding Inf is rejected, as in jmotif-sax. Before, a window
    holding Inf had a NaN SD and took the middle letter ('aaad' in 2.1.0)."""
    base = np.sin(np.arange(60) / 4.0)
    for bad, sign in ((np.inf, "Inf"), (-np.inf, "-Inf")):
        series = base.copy()
        series[30] = bad
        with pytest.raises(ValueError, match=f"^series must be finite, got {sign} at index 30$"):
            sax_via_window(series, 10, 4, 4, None, 0.01)


def test_nan_is_imputed_before_windowing():
    """NaN is filled in by linear interpolation first, so the windows around it get the
    words of the filled series. Before, they took the middle letter (and 'dddd' before
    that)."""
    base = np.sin(np.arange(60) / 4.0)
    series = base.copy()
    series[30] = np.nan
    filled = base.copy()
    filled[30] = base[29] + (base[31] - base[29]) * 1.0 / 2.0
    sax = sax_via_window(series, 10, 4, 4, None, 0.01)
    assert sax == sax_via_window(filled, 10, 4, 4, None, 0.01)
    assert not set(sax.get("cccc", [])) & set(range(21, 31))
