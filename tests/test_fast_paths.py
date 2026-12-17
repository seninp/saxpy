"""The array code gives the bits of the per-point, per-window code of saxpy 2.2.0.

saxpy 2.2.0 ran PAA as a Python loop over the points of one series, looked letters up one
value at a time and converted one sliding window at a time. ``_paa_rows``, ``_znorm_rows``,
``ts_to_string`` and the all-windows path of ``sax_via_window`` (``"unidim"``,
``"independent"`` and ``"energy"``) do the same arithmetic on arrays. The 2.2.0 PAA loop, letter lookup and numerosity reduction are kept below as the
reference; z-normalization is compared with ``_znorm_univariate`` and ``znorm``, which this
change did not touch. Every test compares bits (floats) or strings (words), so a change of
summation order, of a weight or of a tie rule fails here, and so does a new warning.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import saxpy.sax as sax_module
from saxpy.alphabet import cuts_for_asize
from saxpy.paa import _PLAN_CACHE_MAX_LENGTH, _cached_paa_plan, _paa2, _paa_rows
from saxpy.paa import paa as paa_public
from saxpy.sax import is_mindist_zero, sax_by_chunking, sax_via_window, ts_to_string
from saxpy.strfunc import idx2letter
from saxpy.znorm import _znorm_rows, _znorm_univariate, znorm

# the 2.2.0 loops raised no warning; the array code must not either
pytestmark = pytest.mark.filterwarnings("error")

ECG = Path(__file__).resolve().parent.parent / "data" / "ecg0606_1.csv"

# --------------------------------------------------------------------------- 2.2.0 reference


def paa2_2_2_0(ts, paa_num):
    """``saxpy.paa._paa2`` of saxpy 2.2.0, verbatim."""
    ts = [float(x) for x in np.asarray(ts, dtype=float).ravel()]
    length = len(ts)
    if length == paa_num:
        return np.array(ts, dtype=float)

    points_per_segment = length / paa_num
    breaks = [i * points_per_segment for i in range(paa_num + 1)]
    breaks[paa_num] = float(length)

    res = []
    for i in range(paa_num):
        seg_start = breaks[i]
        seg_end = breaks[i + 1]

        frac_begin = math.ceil(seg_start) - seg_start
        frac_end = seg_end - math.floor(seg_end)

        full_begin = int(math.floor(seg_start))
        full_end = int(math.ceil(seg_end))
        if full_end > length:
            full_end = length

        sum_of_elems = 0.0
        for j in range(full_begin, full_end):
            v = ts[j]
            if j == full_begin and frac_begin > 0:
                v *= frac_begin
            if j == full_end - 1 and frac_end > 0:
                v *= frac_end
            sum_of_elems += v

        res.append(sum_of_elems / points_per_segment)

    return np.array(res, dtype=float)


def ts_to_string_2_2_0(series, cuts):
    """``saxpy.sax.ts_to_string`` of saxpy 2.2.0, with ``_symbol_index`` written out."""
    series = np.array(series)
    sax = list()
    for i in range(series.shape[0]):
        sax.append(idx2letter(int(np.searchsorted(cuts, series[i], side="right") - 1)))
    return "".join(sax)


def window_words_2_2_0(series, win_size, paa_size, alphabet_size, znorm_threshold=0.01):
    """The word of every window, as the 2.2.0 loop of ``sax_via_window`` computed it."""
    cuts = cuts_for_asize(alphabet_size)
    return [
        ts_to_string_2_2_0(
            paa2_2_2_0(znorm(series[i : i + win_size], znorm_threshold), paa_size), cuts
        )
        for i in range(len(series) - win_size + 1)
    ]


def independent_words_2_2_0(series, win_size, paa_size, alphabet_size, znorm_threshold=0.01):
    """``"independent"``: the word of each dimension's window, joined."""
    per_dim = [
        window_words_2_2_0(series[:, dim], win_size, paa_size, alphabet_size, znorm_threshold)
        for dim in range(series.shape[1])
    ]
    return ["".join(words) for words in zip(*per_dim, strict=True)]


def energy_words_2_2_0(series, win_size, paa_size, alphabet_size, znorm_threshold=0.01):
    """``"energy"``: the word of each time point (its values across the dimensions), joined
    over the points of the window. The 2.2.0 loop converted a point once per window it is in;
    the conversion does not depend on the window."""
    cuts = cuts_for_asize(alphabet_size)
    points = [
        ts_to_string_2_2_0(paa2_2_2_0(znorm(row, znorm_threshold), paa_size), cuts)
        for row in series
    ]
    return ["".join(points[i : i + win_size]) for i in range(len(series) - win_size + 1)]


def reduce_2_2_0(words, nr_strategy):
    """The numerosity reduction of ``sax_via_window``: word -> positions, in first-seen order."""
    out = {}
    prev_word = ""
    for i, curr_word in enumerate(words):
        if "" != prev_word:
            if "exact" == nr_strategy and prev_word == curr_word:
                continue
            elif "mindist" == nr_strategy and is_mindist_zero(prev_word, curr_word):
                continue
        prev_word = curr_word
        out.setdefault(curr_word, []).append(i)
    return out


# --------------------------------------------------------------------------- helpers


def assert_same_bits(got, want, label=""):
    """Equal shape and equal bits; a failure names the first differing value in hex."""
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, f"{label}: shape {got.shape} != {want.shape}"
    differ = np.flatnonzero(got.ravel().view(np.uint64) != want.ravel().view(np.uint64))
    if differ.size:
        i = int(differ[0])
        g, w = float(got.ravel()[i]), float(want.ravel()[i])
        pytest.fail(f"{label}: {differ.size} values differ, first at {i}: {g.hex()} != {w.hex()}")


def assert_words(got, words, nr_strategy, label=""):
    """``got`` has the words, the positions and the first-seen order of the 2.2.0 loop."""
    want = reduce_2_2_0(words, nr_strategy)
    assert list(got.items()) == list(want.items()), f"{label} nr_strategy={nr_strategy!r}"


KINDS = ("normal", "walk", "negzero", "mixedzero", "nan", "inf", "big")


def make_series(kind, n, rng):
    x = rng.normal(size=n)
    if kind == "walk":
        x = np.cumsum(x)
    elif kind == "negzero":
        x = np.full(n, -0.0)
    elif kind == "mixedzero":
        x = np.where(rng.random(n) < 0.5, -0.0, 0.0)
    elif kind == "nan":
        x[rng.integers(n)] = np.nan
    elif kind == "inf":
        x[rng.integers(n)] = np.inf
        x[rng.integers(n)] = -np.inf
    elif kind == "big":
        x = x * 1e307  # a segment sum overflows to Inf
    return x


@pytest.fixture(scope="module")
def ecg():
    return np.genfromtxt(ECG, delimiter=",")


@pytest.fixture(scope="module")
def flat_stretches():
    """Sines around a constant run, a near-flat run (SD about 0.003) and a large offset."""
    t = np.arange(260.0)
    return np.concatenate(
        [
            np.sin(t / 7.0) + 3,
            np.full(130, 4.2),
            np.sin(t / 5.0),
            5 + 0.001 * (np.arange(130) % 8),
            8.3e13 + np.zeros(110),
            np.sin(t / 9.0) * 1e-3,
        ]
    )


# --------------------------------------------------------------------------- PAA


@pytest.mark.parametrize("kind", KINDS)
def test_paa2_has_the_bits_of_the_2_2_0_loop(kind):
    """Every length from 1 to 40 and a few longer, each reduced to a spread of sizes.

    The sizes include the length itself (the copy, which keeps -0.0), divisors (whole
    segments) and non-divisors (fractional boundaries, segments of unequal width).
    """
    checked = 0
    for n in list(range(1, 41)) + [97, 100, 128, 150, 255, 256, 300, 999, 1000]:
        sizes = {1, 2, 3, 4, 5, 7, 8, 10, 16, 31, 32, 60, 97, 100, n, n - 1}
        for w in sorted(s for s in sizes if 1 <= s <= n):
            x = make_series(kind, n, np.random.default_rng([KINDS.index(kind), n, w]))
            assert_same_bits(_paa2(x, w), paa2_2_2_0(x, w), f"{kind} {n}->{w}")
            checked += 1
    assert checked > 400  # the loops above ran


def test_paa2_with_more_segments_than_points_is_unchanged():
    """``paa`` rejects this, but ``_paa2`` gave an answer; here a segment can be one point
    with both a begin and an end weight, applied in that order."""
    for n in range(1, 12):
        for w in range(n + 1, 40):
            x = np.random.default_rng([n, w]).normal(size=n)
            assert_same_bits(_paa2(x, w), paa2_2_2_0(x, w), f"{n}->{w}")


def test_paa2_returns_a_new_array():
    x = np.arange(12.0)
    for w in (12, 4, 5):
        assert not np.shares_memory(_paa2(x, w), x)


def test_paa_rows_converts_each_row_as_paa2_does():
    """Many rows at once, as ``sax_via_window`` passes them: an array and overlapping windows."""
    rng = np.random.default_rng(2)
    for n, w in ((128, 8), (100, 3), (97, 10), (64, 64), (33, 1), (300, 100)):
        rows = np.cumsum(rng.normal(size=(40, n)), axis=1)
        out = _paa_rows(rows, w)
        assert out.shape == (40, w)
        for i in range(40):
            assert_same_bits(out[i], paa2_2_2_0(rows[i], w), f"{n}->{w} row {i}")

    x = np.cumsum(rng.normal(size=400))
    windows = np.lib.stride_tricks.sliding_window_view(x, 50)
    for w in (5, 7, 50):
        out = _paa_rows(windows, w)
        for i in (0, 1, 173, 350):
            assert_same_bits(out[i], paa2_2_2_0(x[i : i + 50], w), f"window {i} ->{w}")


def test_long_series_have_the_same_bits_and_stay_out_of_the_plan_cache():
    """40,000 points need segment indices beyond 16 bits."""
    misses = _cached_paa_plan.cache_info().misses
    for n, w in ((_PLAN_CACHE_MAX_LENGTH + 1, 7), (5001, 1000), (40_000, 7)):
        x = np.cumsum(np.random.default_rng(n).normal(size=n))
        assert_same_bits(_paa2(x, w), paa2_2_2_0(x, w), f"{n}->{w}")
    assert _cached_paa_plan.cache_info().misses == misses


def test_public_paa_has_the_bits_of_the_2_2_0_loop():
    rng = np.random.default_rng(6)
    x = np.cumsum(rng.normal(size=250))
    for w in (1, 3, 97, 250):
        assert_same_bits(paa_public(x, w), paa2_2_2_0(x, w), f"250->{w}")
    multi = rng.normal(size=(60, 3))
    for sax_type in ("repeat", "energy"):
        out = paa_public(multi, 7, sax_type)
        for dim in range(3):
            assert_same_bits(out[:, dim], paa2_2_2_0(multi[:, dim], 7), f"{sax_type} dim {dim}")


@pytest.mark.parametrize(
    "size", [np.int8(4), np.uint8(4), np.int16(7), np.int64(7), np.array(4), True]
)
def test_paa_takes_the_segment_counts_2_2_0_took(size):
    """NumPy's narrow integers, a 0-d array and (for ``_paa2``) ``True``, which counts as 1."""
    x = np.cumsum(np.random.default_rng(11).normal(size=200))
    assert_same_bits(_paa2(x, size), paa2_2_2_0(x, size), repr(size))
    if size is not True:  # paa() rejects a bool, as before
        assert_same_bits(paa_public(x, size), paa2_2_2_0(x, size), repr(size))
    # a plan built for this size must still serve the plain int
    assert_same_bits(paa_public(x, int(size)), paa2_2_2_0(x, int(size)), f"int({size!r})")


@pytest.mark.parametrize("size", [np.uint64(8), np.uint64(7)])
def test_paa_takes_a_uint64_segment_count(size):
    """2.2.0 raised a TypeError for an ``np.uint64`` size under NumPy 1.x, where ``np.uint64 + 1``
    is a float; now it gives the PAA of ``int(size)``. 8 divides the 200 points (the reshape
    path), 7 does not. The plan cache is cleared, or a plan cached for ``7`` would serve
    ``np.uint64(7)``."""
    _cached_paa_plan.cache_clear()
    x = np.cumsum(np.random.default_rng(11).normal(size=200))
    assert_same_bits(paa_public(x, size), paa2_2_2_0(x, int(size)), repr(size))
    assert_same_bits(_paa2(x, size), paa2_2_2_0(x, int(size)), repr(size))


def test_paa2_rejects_a_float_segment_count_as_before():
    for f in (paa2_2_2_0, _paa2):
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            f([1.0, 2.0, 3.0, 4.0, 5.0], 2.0)
    # ... also when the plan for 2 segments is already cached
    _paa2([1.0, 2.0, 3.0, 4.0, 5.0], 2)
    with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
        _paa2([1.0, 2.0, 3.0, 4.0, 5.0], 2.0)


def test_paa_raises_no_floating_point_error_under_seterr_raise():
    """The 2.2.0 loop was plain Python arithmetic, so the caller's ``np.seterr`` did not apply."""
    cases = [([5e-324] * 3, 2), ([1e-310, 2e-310, 3e-310, 1e-310], 3), ([1e308] * 4, 3)]
    with np.errstate(all="raise"):
        for x, w in cases:
            assert_same_bits(paa_public(x, w), paa2_2_2_0(x, w), f"{x}->{w}")


# --------------------------------------------------------------------------- letters


@pytest.mark.parametrize("alphabet_size", range(2, 21))
def test_ts_to_string_gives_the_letters_of_the_per_value_lookup(alphabet_size):
    rng = np.random.default_rng(alphabet_size)
    cuts = cuts_for_asize(alphabet_size)
    on_the_cuts = cuts[1:]
    just_off = np.concatenate(
        [np.nextafter(on_the_cuts, -np.inf), np.nextafter(on_the_cuts, np.inf)]
    )
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e300, -1e300, 5e-324, -5e-324])
    values = np.concatenate([rng.normal(size=500), on_the_cuts, just_off, special])
    rng.shuffle(values)
    assert ts_to_string(values, cuts) == ts_to_string_2_2_0(values, cuts)


def test_ts_to_string_on_integer_bool_and_list_input():
    cuts = cuts_for_asize(4)  # 0 and False lie on the cut at 0.0
    for values in ([-3, -1, 0, 1, 3], [True, False, True], np.arange(-4, 5, dtype=np.int8)):
        assert ts_to_string(values, cuts) == ts_to_string_2_2_0(values, cuts)
    assert ts_to_string([-1.0, 0.0, 1.0], list(cuts)) == "acd"


def test_ts_to_string_inputs_that_take_the_per_value_loop():
    """An empty or 2-D series, and objects in the series or in the cuts.

    With objects NumPy compares NaN by Python's rules, and a lookup of the whole series then
    gives other letters after a NaN than one lookup per value.
    """
    cuts = cuts_for_asize(4)
    for unusable_cuts in (None, 5, 5.0, np.array([[-np.inf, 0.0]]), [[-np.inf, 0.0], [1.0]]):
        assert ts_to_string([], unusable_cuts) == ""  # no value, so the cuts were never read

    with pytest.raises(TypeError):
        ts_to_string(np.zeros((3, 2)), cuts)
    for to_string in (ts_to_string_2_2_0, ts_to_string):
        for cuts_of_another_shape in (5.0, np.array([[-np.inf, 0.0]])):
            with pytest.raises(ValueError):
                to_string([0.5], cuts_of_another_shape)

    values = [0.7, np.nan, 0.6, -1.0, np.nan, 0.1, 0.2]
    objects = np.array(values, dtype=object)
    assert ts_to_string(objects, cuts) == ts_to_string_2_2_0(objects, cuts) == "ddcadcc"
    object_cuts = np.array([-np.inf, 0, 1], dtype=object)
    assert ts_to_string(values, object_cuts) == ts_to_string_2_2_0(values, object_cuts)


def test_ts_to_string_with_cuts_that_are_not_sorted():
    """Not a valid alphabet, but 2.2.0 returned letters for it; they are the same letters.

    Searching the whole series in one call, NumPy 1.22, 1.26, 2.2 and 2.4 find other positions
    for unsorted cuts, or cuts with a NaN; NumPy 2.5 does not. If ``ts_to_string`` stops
    sending such cuts to the per-value loop, only NumPy before 2.5 fails here.
    """
    values = np.append(np.random.default_rng(12).normal(size=300), [np.nan, 0.3])
    for cuts in ([-np.inf, 0.5, -0.5, 1.0, 0.0], [-np.inf, -0.5, np.nan, 0.5], [-np.inf, -1, 0, 1]):
        assert ts_to_string(values, cuts) == ts_to_string_2_2_0(values, cuts), cuts


@pytest.mark.parametrize("to_string", [ts_to_string_2_2_0, ts_to_string])
def test_ts_to_string_keeps_the_index_error(to_string):
    """Cuts without the leading -inf, or with more than 20 entries, give an index outside a-t."""
    with pytest.raises(ValueError, match="A wrong idx value supplied."):
        to_string([-5.0, 0.5], [0.0, 1.0])
    cuts21 = np.concatenate([[-np.inf], np.arange(20.0)])
    assert to_string([18.5], cuts21) == "t"  # index 19, the last letter
    with pytest.raises(ValueError, match="A wrong idx value supplied."):
        to_string([19.5], cuts21)  # index 20


# --------------------------------------------------------------------------- z-normalization


def test_znorm_rows_has_the_bits_of_znorm_univariate(flat_stretches):
    rng = np.random.default_rng(7)
    blocks = [
        np.cumsum(rng.normal(size=(60, 100)), axis=1),
        rng.normal(size=(60, 100)) * 1e-3,  # SD below the 0.01 threshold
        rng.normal(size=(60, 100)) * 0.01,  # SD on both sides of it
        1e13 + np.zeros((5, 100)),  # constant at a large offset: SD 0 by the two-pass formula
        8.3e13 + rng.normal(size=(20, 100)),
        # one-ulp steps at 1e15: the correction term sum(d)**2 / n is as large as sum(d**2)
        1e15 + 0.125 * rng.integers(0, 4, size=(200, 100)),
        rng.normal(size=(20, 100)) * 1e300,  # d * d overflows: SD inf or NaN
        np.lib.stride_tricks.sliding_window_view(flat_stretches, 100)[::7],
    ]
    for b, rows in enumerate(blocks):
        for threshold in (0.01, 1e-9, 0.5):
            out = _znorm_rows(rows, threshold)
            for i in range(len(rows)):
                assert_same_bits(
                    out[i], _znorm_univariate(rows[i], threshold), f"block {b} row {i}"
                )
    assert np.count_nonzero(_znorm_rows(blocks[5], 0.01).any(axis=1)) > 150  # mostly not flat


def test_a_row_with_sd_equal_to_the_threshold_is_normalized():
    """Flat means SD below the threshold; a row exactly at it is not flat."""
    rows = np.array([[-1.0, 1.0], [-2.0, 2.0], [3.0, 5.0], [7.5, 7.5]])  # SD 1, 2, 1, 0
    for threshold in (1.0, np.nextafter(1.0, 2.0), 2.0):
        out = _znorm_rows(rows, threshold)
        for i in range(len(rows)):
            assert_same_bits(out[i], _znorm_univariate(rows[i], threshold), f"row {i}")
    assert_same_bits(_znorm_rows(rows, 1.0)[0], [-1.0, 1.0])
    assert_same_bits(_znorm_rows(rows, np.nextafter(1.0, 2.0))[0], [0.0, 0.0])
    assert list(sax_via_window(np.tile([-1.0, 1.0], 10), 2, 2, 3, "none", 1.0)) == ["ac", "ca"]


@pytest.mark.parametrize("scale,raises", [(1e-140, False), (1e-150, False), (1e-160, True)])
def test_tiny_values_under_seterr_raise_behave_as_window_by_window(scale, raises):
    """The per-window code did the mean and the variance in Python floats and divided no flat
    window, so an underflow there was not an error under a caller's ``np.seterr``. An
    underflow in ``d * d`` (values near 1e-160) was a NumPy operation and raised."""
    series = np.sin(np.arange(40.0)) * scale
    with np.errstate(all="raise"):
        if raises:
            with pytest.raises(FloatingPointError, match="underflow"):
                window_words_2_2_0(series, 7, 3, 3)
            with pytest.raises(FloatingPointError, match="underflow"):
                sax_via_window(series, 7, 3, 3, "none")
        else:
            words = window_words_2_2_0(series, 7, 3, 3)
            assert_words(sax_via_window(series, 7, 3, 3, "none"), words, "none", f"scale {scale}")


def test_flat_window_is_not_divided_under_seterr_warn():
    """``_znorm_univariate`` returns zeros for a flat window without dividing it. A deviation
    of 1e-320 over an SD below the threshold underflows if divided, so a division would add an
    underflow warning that 2.2.0 did not give."""
    series = np.array([-1e-3, 1e-320, 1e-3])
    with np.errstate(all="ignore", under="warn"):
        with warnings.catch_warnings(record=True) as old:
            warnings.simplefilter("always")
            words = window_words_2_2_0(series, 3, 1, 3)
        with warnings.catch_warnings(record=True) as new:
            warnings.simplefilter("always")
            got = sax_via_window(series, 3, 1, 3, "none")
    assert {str(w.message) for w in new} == {str(w.message) for w in old}
    assert_words(got, words, "none", "flat window")


def test_znorm_rows_on_one_column_gives_zeros():
    """A one-point window has SD 0 and becomes 0, as in ``_znorm_univariate``."""
    assert_same_bits(_znorm_rows(np.array([[3.5], [-2.0], [0.0]]), 0.01), np.zeros((3, 1)))


# --------------------------------------------------------------------------- sliding window

# (window, PAA size, alphabet): whole and fractional segments, PAA size equal to the window,
# one letter per window, the largest alphabet, one-point windows, one window for the series
SETTINGS = [
    (100, 4, 4),
    (100, 3, 3),
    (120, 8, 6),
    (50, 50, 5),
    (37, 1, 2),
    (64, 7, 20),
    (1, 1, 4),
    (2299, 9, 3),
]


@pytest.mark.parametrize("win_size,paa_size,alphabet_size", SETTINGS)
def test_sax_via_window_words_on_ecg(ecg, win_size, paa_size, alphabet_size):
    words = window_words_2_2_0(ecg, win_size, paa_size, alphabet_size)
    for nr_strategy in ("none", None, "exact", "mindist"):
        got = sax_via_window(ecg, win_size, paa_size, alphabet_size, nr_strategy)
        assert_words(got, words, nr_strategy)


@pytest.mark.parametrize("win_size,paa_size,alphabet_size", [(100, 4, 4), (90, 7, 5), (30, 30, 3)])
def test_sax_via_window_words_on_flat_and_near_flat_stretches(
    flat_stretches, win_size, paa_size, alphabet_size
):
    for threshold in (0.01, 1e-6):
        words = window_words_2_2_0(flat_stretches, win_size, paa_size, alphabet_size, threshold)
        for nr_strategy in ("none", "exact", "mindist"):
            got = sax_via_window(
                flat_stretches, win_size, paa_size, alphabet_size, nr_strategy, threshold
            )
            assert_words(got, words, nr_strategy, f"threshold={threshold}")


# with a 100-point window: blocks of 1, 2 and 10 windows, and one block for all 601
@pytest.mark.parametrize("block_values", [1, 250, 1000, 70_000])
def test_the_block_size_does_not_change_the_words(ecg, monkeypatch, block_values):
    """Windows are converted in blocks; numerosity reduction carries across their edges."""
    series = ecg[:700]
    words = window_words_2_2_0(series, 100, 4, 4)
    monkeypatch.setattr(sax_module, "_BLOCK_VALUES", block_values)
    for nr_strategy in ("none", "exact", "mindist"):
        assert_words(sax_via_window(series, 100, 4, 4, nr_strategy), words, nr_strategy)


def test_a_1d_series_is_converted_all_windows_together(ecg, monkeypatch):
    """The per-window code calls ``znorm`` once a window; the all-windows path never does.
    ``"repeat"`` and a threshold that is not a float stay with the per-window code."""

    def per_window(*args, **kwargs):
        raise AssertionError("converted window by window")

    monkeypatch.setattr(sax_module, "znorm", per_window)
    series = ecg[:300]
    sax_via_window(series, 60, 5, 4)
    sax_via_window(series, np.int64(60), np.int8(5), 4)
    sax_via_window(series, 300, 5, 4)  # one window
    sax_via_window(series, 60, 5, 4, znorm_threshold=np.float64(0.01))
    two = np.column_stack([series, series[::-1]])
    sax_via_window(two, 60, 5, 4, sax_type="independent")
    sax_via_window(two, 60, 2, 4, sax_type="energy")
    for args, kwargs in (
        ((series.reshape(-1, 1), 60, 5, 4), {}),  # a column
        ((series, 60, 5, 4), {"znorm_threshold": np.float32(0.01)}),
        ((series, 60, 5, 4), {"znorm_threshold": 1}),
        ((two, 60, 5, 4), {"sax_type": "repeat"}),
        ((two, 60, 5, 4), {"sax_type": "independent", "znorm_threshold": np.float32(0.01)}),
        ((two, 60, 2, 4), {"sax_type": "energy", "znorm_threshold": 1}),
    ):
        with pytest.raises(AssertionError, match="window by window"):
            sax_via_window(*args, **kwargs)


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.int64])
def test_numpy_integer_sizes_give_the_2_2_0_words(ecg, int_type):
    """A narrow integer overflows in ``32768 // win_size`` and ``k + paa_size`` unless converted."""
    for series, win_size in ((ecg[:120], int_type(100)), (ecg[:400], 100)):
        words = window_words_2_2_0(series, 100, 4, 4)
        got = sax_via_window(series, win_size, int_type(4), 4, "exact")
        assert_words(got, words, "exact", f"{int_type.__name__} window {type(win_size).__name__}")


class NothingIsFlat(float):
    """A threshold that every standard deviation reaches, whatever its value."""

    def __le__(self, other):
        return True


def test_a_threshold_that_is_not_a_float_gives_the_per_window_words():
    """NumPy compares an SD with an ``np.float32`` threshold in float32. This series has
    windows whose SD is within half a float32 ulp of 0.01."""
    series = np.array([0.0, 0.019999999, 0.0, 0.019999999, 1.0])
    for threshold in (np.float32(0.01), np.float16(0.01), 1, 10**400, NothingIsFlat(0.5)):
        words = window_words_2_2_0(series, 2, 2, 3, threshold)
        got = sax_via_window(series, 2, 2, 3, None, threshold)
        assert_words(got, words, None, f"threshold={threshold!r}"[:40])


def test_inputs_the_per_window_code_handles_behave_as_before(ecg):
    series = ecg[:300]
    words = window_words_2_2_0(series, 60, 5, 4)

    # a one-column 2-D series, and a 0-d array as PAA size
    assert_words(sax_via_window(series.reshape(-1, 1), 60, 5, 4, "exact"), words, "exact")
    assert_words(sax_via_window(series, 60, np.array(5), 4, "exact"), words, "exact")

    # a window longer than the series has no windows
    assert dict(sax_via_window(series, 301, 5, 4)) == {}

    # the errors of the per-window code
    with pytest.raises(ValueError, match="PAA size cannot be greater than the window size."):
        sax_via_window(series, 4, 5, 4)
    with pytest.raises(ValueError, match="PAA segment size must be a positive integer."):
        sax_via_window(series, 60, 0, 4)
    for win_size, paa_size in ((60.0, 5), (60, 5.0), (60, True)):
        with pytest.raises(TypeError):
            sax_via_window(series, win_size, paa_size, 4)


@pytest.fixture(scope="module")
def three_dims(ecg, flat_stretches):
    """Three dimensions: two stretches of ecg0606 and one with flat and near-flat runs."""
    return np.column_stack([ecg[:700], ecg[900:1600], flat_stretches[150:850]])


@pytest.mark.parametrize(
    "win_size,paa_size,alphabet_size",
    [(50, 7, 5), (100, 4, 4), (1, 1, 3), (30, 30, 20), (700, 9, 6)],
)
def test_independent_words_are_the_2_2_0_words_of_each_dimension(
    three_dims, win_size, paa_size, alphabet_size
):
    words = independent_words_2_2_0(three_dims, win_size, paa_size, alphabet_size)
    for nr_strategy in ("none", "exact", "mindist"):
        got = sax_via_window(
            three_dims, win_size, paa_size, alphabet_size, nr_strategy, sax_type="independent"
        )
        assert_words(got, words, nr_strategy)


@pytest.mark.parametrize(
    "win_size,paa_size,alphabet_size", [(1, 3, 4), (5, 2, 3), (40, 1, 6), (700, 3, 20)]
)
def test_energy_words_are_the_2_2_0_words_of_each_time_point(
    three_dims, win_size, paa_size, alphabet_size
):
    words = energy_words_2_2_0(three_dims, win_size, paa_size, alphabet_size)
    for nr_strategy in ("none", "exact", "mindist"):
        got = sax_via_window(
            three_dims, win_size, paa_size, alphabet_size, nr_strategy, sax_type="energy"
        )
        assert_words(got, words, nr_strategy)


def test_multidimensional_modes_on_one_dimension_and_with_other_argument_types(three_dims):
    one = three_dims[:300, :1]
    words = independent_words_2_2_0(one, 40, 5, 4)
    assert_words(sax_via_window(one, 40, 5, 4, "exact", sax_type="independent"), words, "exact")
    words = energy_words_2_2_0(one, 3, 1, 4)
    assert_words(sax_via_window(one, 3, 1, 4, "exact", sax_type="energy"), words, "exact")

    series = three_dims[:300]
    for threshold in (0.01, np.float64(0.01), np.float32(0.01), 1):  # the last two: per window
        words = independent_words_2_2_0(series, 100, 4, 4, threshold)
        got = sax_via_window(
            series, np.int16(100), np.uint8(4), 4, "exact", threshold, sax_type="independent"
        )
        assert_words(got, words, "exact", f"independent, threshold {threshold!r}")
        words = energy_words_2_2_0(series, 6, 2, 4, threshold)
        got = sax_via_window(
            series, np.int16(6), np.int8(2), 4, "exact", threshold, sax_type="energy"
        )
        assert_words(got, words, "exact", f"energy, threshold {threshold!r}")


@pytest.mark.parametrize("threshold", [0.01, 0.1, 1.0, np.float64(0.3)])
def test_multidimensional_modes_use_the_threshold(three_dims, threshold):
    """Rows and windows whose standard deviation lies between 0.01 and the other thresholds."""
    t = np.arange(40.0)
    wobble = np.column_stack([t, t + 0.05, t - 0.05])  # each time point has SD 0.04
    steps = np.column_stack([np.tile([0.0, 0.05], 20), np.sin(t)])  # windows of SD 0.025
    for series in (wobble, steps, three_dims[:200]):
        for paa_size in (1, 2):
            words = energy_words_2_2_0(series, 2, paa_size, 3, threshold)
            got = sax_via_window(series, 2, paa_size, 3, "none", threshold, sax_type="energy")
            assert_words(got, words, "none", f"energy, threshold {threshold}")
            words = independent_words_2_2_0(series, 4, paa_size, 3, threshold)
            got = sax_via_window(series, 4, paa_size, 3, "none", threshold, sax_type="independent")
            assert_words(got, words, "none", f"independent, threshold {threshold}")


def test_multidimensional_modes_on_other_layouts_and_many_dimensions(ecg, three_dims):
    """Fortran order, a reversed and strided view, 5 and 70 dimensions, and none."""
    many = np.lib.stride_tricks.sliding_window_view(ecg[:400], 70)[:150:3]  # 50 points, 70 dims
    five = np.column_stack([ecg[i : i + 150] for i in (0, 200, 400, 600, 800)])
    layouts = (np.asfortranarray(three_dims[:150]), three_dims[:300:2, ::-1], five, many)
    for series in layouts:
        words = independent_words_2_2_0(np.asarray(series), 30, 5, 4)
        got = sax_via_window(series, 30, 5, 4, "exact", sax_type="independent")
        assert_words(got, words, "exact", f"independent {series.shape}")
        paa_size = min(3, series.shape[1])
        words = energy_words_2_2_0(np.asarray(series), 4, paa_size, 4)
        got = sax_via_window(series, 4, paa_size, 4, "exact", sax_type="energy")
        assert_words(got, words, "exact", f"energy {series.shape}")
    words = energy_words_2_2_0(many, 3, 70, 5)
    assert_words(sax_via_window(many, 3, 70, 5, "exact", sax_type="energy"), words, "exact")

    # no dimensions: every window is the empty word, as window by window
    none = sax_via_window(np.empty((4, 0)), 2, 1, 3, None, sax_type="independent")
    assert dict(none) == {"": [0, 1, 2]}


def test_multidimensional_modes_keep_their_errors(three_dims):
    series = three_dims[:100]
    with pytest.raises(ValueError, match="PAA segment size cannot exceed the series length"):
        sax_via_window(series, 5, 4, 3, sax_type="energy")  # more segments than dimensions
    for sax_type in ("energy", "independent"):
        with pytest.raises(ValueError, match="PAA segment size must be a positive integer"):
            sax_via_window(series, 5, 0, 3, sax_type=sax_type)
    with pytest.raises(ValueError, match="PAA size cannot be greater than the window size"):
        sax_via_window(series, 5, 6, 3, sax_type="independent")
    for sax_type in ("energy", "independent"):
        with pytest.raises(ValueError, match="Must pass a multidimensional time-series"):
            sax_via_window(series[:, 0], 5, 2, 3, sax_type=sax_type)
        assert dict(sax_via_window(series, 101, 2, 3, sax_type=sax_type)) == {}  # no window


@pytest.mark.parametrize("block_values", [1, 250, 70_000])
def test_the_block_size_does_not_change_the_multidimensional_words(
    three_dims, monkeypatch, block_values
):
    series = three_dims[:260]
    independent = independent_words_2_2_0(series, 100, 4, 4)
    energy = energy_words_2_2_0(series, 6, 2, 4)
    monkeypatch.setattr(sax_module, "_BLOCK_VALUES", block_values)
    got = sax_via_window(series, 100, 4, 4, "exact", sax_type="independent")
    assert_words(got, independent, "exact")
    assert_words(sax_via_window(series, 6, 2, 4, "exact", sax_type="energy"), energy, "exact")


def test_sax_by_chunking_has_the_letters_of_the_2_2_0_steps():
    rng = np.random.default_rng(10)
    for n, paa_size, alphabet_size in ((128, 8, 4), (100, 8, 4), (97, 10, 6), (64, 64, 20)):
        for _ in range(25):
            x = np.cumsum(rng.normal(size=n))
            want = ts_to_string_2_2_0(paa2_2_2_0(znorm(x), paa_size), cuts_for_asize(alphabet_size))
            assert sax_by_chunking(x, paa_size, alphabet_size) == want
    x = np.cumsum(rng.normal(size=300))
    want = ts_to_string_2_2_0(paa2_2_2_0(znorm(x), 4), cuts_for_asize(3))
    assert sax_by_chunking(x, np.uint8(4)) == want
