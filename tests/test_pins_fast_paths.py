"""PAA bits and sliding-window words, pinned; the per-window and per-value code against them.

The bits equal those of the per-point PAA loop of saxpy 2.2.0, and the words those of its
per-window conversion. The pins are sha256 digests (first 16 hex digits) of what saxpy
147117a returns, the same on NumPy 1.22.0 and 2.5.5. The inputs are the bundled ECG and
seeded walks, with no libm call, and hold no NaN or Inf (their bits differ between CPUs).
Run this file as a script to print the digests after a deliberate change.
"""

import hashlib

import numpy as np
import pytest

import saxpy.sax as sax_module
from saxpy import ecg0606_path
from saxpy.alphabet import cuts_for_asize
from saxpy.paa import _paa2, _paa_rows, paa
from saxpy.sax import _symbol_index, sax_by_chunking, sax_via_window, ts_to_string
from saxpy.strfunc import idx2letter

ECG = np.genfromtxt(ecg0606_path(), delimiter=",")
FLAT = np.concatenate(
    [np.full(130, 4.2), 5 + 0.001 * (np.arange(130) % 8), 8.3e13 + np.zeros(110), ECG[300:630]]
)
THREE = np.column_stack([ECG[:700], ECG[900:1600], FLAT])
# (window, PAA size, alphabet): whole and fractional segments, PAA size equal to the window,
# one letter a window, the largest alphabet, one-point windows, one window for the series
UNIDIM = [
    (100, 4, 4),
    (100, 3, 3),
    (120, 8, 6),
    (50, 50, 5),
    (37, 1, 2),
    (64, 7, 20),
    (1, 1, 4),
    (2299, 9, 3),
]
INDEPENDENT = [(50, 7, 5), (100, 4, 4), (1, 1, 3), (30, 30, 20), (700, 9, 6)]
ENERGY = [(1, 3, 4), (5, 2, 3), (40, 1, 6), (700, 3, 20)]


def _digest(update):
    h = hashlib.sha256()
    update(
        lambda x: h.update(
            x if isinstance(x, bytes) else np.ascontiguousarray(x, dtype=float).tobytes()
        )
    )
    return h.hexdigest()[:16]


def paa_bits(add):
    """Every length from 1 to 40 and three longer, each to a spread of sizes: a walk and a
    series of signed zeros; then rows at once, a 40,000-point series and the public paa."""
    for n in [*range(1, 41), 97, 128, 1000]:
        rng = np.random.default_rng(n)
        walk = rng.normal(size=n).cumsum()
        zeros = np.where(rng.random(n) < 0.5, -0.0, 0.0)
        for w in sorted(s for s in {1, 2, 3, 4, 5, 7, 8, 10, 16, 31, 32, n - 1, n} if 1 <= s <= n):
            add(_paa2(walk, w))
            add(_paa2(zeros, w))
    rng = np.random.default_rng(2)
    for n, w in ((128, 8), (100, 3), (97, 10), (64, 64), (33, 1)):
        add(_paa_rows(rng.normal(size=(40, n)).cumsum(axis=1), w))
    windows = np.lib.stride_tricks.sliding_window_view(ECG[:400], 50)
    for w in (5, 7, 50):
        add(_paa_rows(windows, w))
    add(_paa2(np.random.default_rng(3).normal(size=40_000).cumsum(), 7))
    for w in (1, 3, 97, 250):
        add(paa(ECG[:250], w))
    for sax_type in ("repeat", "energy"):
        add(paa(THREE[:60], 7, sax_type))


def words(series, setting, sax_type="unidim"):
    def update(add):
        for nr_strategy in ("none", "exact", "mindist"):
            got = sax_via_window(series, *setting, nr_strategy, sax_type=sax_type)
            add(repr(list(got.items())).encode())

    return _digest(update)


PAA_BITS = "1001774fec4fa6df"
UNIDIM_WORDS = [
    "b201ae50abec9254",
    "9a6e81ec6e34880c",
    "02ca5f2262fe2f39",
    "d6c0a128080238eb",
    "62d90d26575735d3",
    "a33a7e3ef90b067f",
    "6bb2cac39a186a5a",
    "6ee40c0a6f4240af",
]
FLAT_WORDS = ["3ba46e1a416c7d49", "c58583230c3cc138", "fad99738dffd9e60"]
INDEPENDENT_WORDS = [
    "f44340db6c108431",
    "8899361f43e41d63",
    "e56ee346cc175dd0",
    "319cdcc58488c68d",
    "c73b76f1bda89205",
]
ENERGY_WORDS = ["3bfedac25b55370d", "18e213f895f9f598", "1b8c2dc2422c66e2", "2d54c412877b6edc"]
BLOCK_WORDS = "e24b62415f041f80"
BLOCK_WORDS_INDEPENDENT = "a4e231dde38ef41f"
CHUNKING = [
    "bdccecdcce",
    "bbbbbbbbbbbbbbbcccddeefhijlmnopqqqrrrssrrrrrqqqqpppppnnnnnnnmmlm",
    "acbcccbbdacbcdbccdbcbbcbbbcbcbb",
]


def test_paa_bits():
    assert _digest(paa_bits) == PAA_BITS


def test_unidim_words_on_ecg0606():
    """Words, positions and first-seen order under none, exact and mindist."""
    assert [words(ECG, s) for s in UNIDIM] == UNIDIM_WORDS
    assert [words(FLAT, s) for s in UNIDIM[:3]] == FLAT_WORDS


@pytest.mark.parametrize("block_values", [1, 250, 1000, 70_000])
def test_the_block_size_does_not_change_the_words(monkeypatch, block_values):
    """Blocks of 1, 2 and 10 windows and one block for all 601: numerosity reduction carries
    across their edges."""
    monkeypatch.setattr(sax_module, "_BLOCK_VALUES", block_values)
    assert words(ECG[:700], (100, 4, 4)) == BLOCK_WORDS
    assert words(THREE[:300], (100, 4, 4), "independent") == BLOCK_WORDS_INDEPENDENT


def test_multidimensional_words():
    assert [words(THREE, s, "independent") for s in INDEPENDENT] == INDEPENDENT_WORDS
    assert [words(THREE, s, "energy") for s in ENERGY] == ENERGY_WORDS


def chunking():
    return [
        sax_by_chunking(ECG[:n], w, a) for n, w, a in ((300, 10, 6), (64, 64, 20), (1000, 31, 4))
    ]


def test_chunking_letters():
    assert chunking() == CHUNKING


def test_ts_to_string_inputs_that_take_the_per_value_loop():
    """An empty or 2-D series, and objects in the series or in the cuts. With objects NumPy
    compares NaN by Python's rules, and one lookup of the whole series gives other letters
    after a NaN than a lookup of each value: "ddcadcc" is what the per-value loop gives."""
    cuts = cuts_for_asize(4)
    for unusable_cuts in (None, 5, 5.0, np.array([[-np.inf, 0.0]]), [[-np.inf, 0.0], [1.0]]):
        assert ts_to_string([], unusable_cuts) == ""  # no value, so the cuts were never read
    with pytest.raises(TypeError):
        ts_to_string(np.zeros((3, 2)), cuts)
    for cuts_of_another_shape in (5.0, np.array([[-np.inf, 0.0]])):
        with pytest.raises(ValueError):
            ts_to_string([0.5], cuts_of_another_shape)
    values = [0.7, np.nan, 0.6, -1.0, np.nan, 0.1, 0.2]
    assert ts_to_string(np.array(values, dtype=object), cuts) == "ddcadcc"
    assert ts_to_string(values, np.array([-np.inf, 0, 1], dtype=object)) == "bcbacbb"


@pytest.mark.parametrize(("win_size", "paa_size"), [(60.0, 5), (60, 5.0), (60, True)])
def test_a_size_that_is_not_an_integer_is_a_type_error(win_size, paa_size):
    """A float or a bool does not take the vectorized path, where it would be used as a number."""
    with pytest.raises(TypeError):
        sax_via_window(ECG[:300], win_size, paa_size, 4)


class Threshold(float):
    """Equal to its float but not a float by type, so sax_via_window goes window by window."""


@pytest.mark.parametrize("nr_strategy", ["none", "exact", "mindist"])
@pytest.mark.parametrize(
    ("sax_type", "series", "sizes"),
    [
        ("unidim", ECG[:400], (100, 4, 4)),
        ("independent", THREE[:300], (100, 4, 4)),
        ("independent", THREE[:300, :1], (40, 5, 4)),
        ("energy", THREE[:300], (6, 2, 4)),
        ("energy", THREE[:300, :1], (3, 1, 4)),
    ],
    ids=["unidim", "independent", "independent, one column", "energy", "energy, one column"],
)
def test_per_window_code_gives_the_words_of_the_vectorized_path(
    sax_type, series, sizes, nr_strategy
):
    fast = sax_via_window(series, *sizes, nr_strategy, 0.01, sax_type=sax_type)
    slow = sax_via_window(series, *sizes, nr_strategy, Threshold(0.01), sax_type=sax_type)
    assert fast
    assert [(w, list(p)) for w, p in slow.items()] == [(w, list(p)) for w, p in fast.items()]


def test_ts_to_string_with_cuts_that_are_not_sorted():
    """Not a valid alphabet, but letters come back: those of one ``_symbol_index`` call for
    each value. One search of the whole series finds other positions on NumPy before 2.5."""
    values = np.append(np.random.default_rng(12).normal(size=300), [np.nan, 0.3])
    for cuts in ([-np.inf, 0.5, -0.5, 1.0, 0.0], [-np.inf, -0.5, np.nan, 0.5], [-np.inf, -1, 0, 1]):
        want = "".join(idx2letter(_symbol_index(v, np.asarray(cuts))) for v in values)
        assert ts_to_string(values, cuts) == want, cuts


if __name__ == "__main__":
    print("PAA_BITS =", repr(_digest(paa_bits)))
    print("UNIDIM_WORDS =", repr([words(ECG, s) for s in UNIDIM]))
    print("FLAT_WORDS =", repr([words(FLAT, s) for s in UNIDIM[:3]]))
    print("INDEPENDENT_WORDS =", repr([words(THREE, s, "independent") for s in INDEPENDENT]))
    print("ENERGY_WORDS =", repr([words(THREE, s, "energy") for s in ENERGY]))
    print("BLOCK_WORDS =", repr(words(ECG[:700], (100, 4, 4))))
    print("BLOCK_WORDS_INDEPENDENT =", repr(words(THREE[:300], (100, 4, 4), "independent")))
    print("CHUNKING =", repr(chunking()))
