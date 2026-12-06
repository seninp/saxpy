"""Testing brute force discord search implementation."""

import math
import random

import numpy as np
import pytest

from saxpy.discord import find_discords_brute_force


def _tie_heavy_series():
    """A periodic series whose aligned windows are identical (distance-0 ties),
    with one injected anomaly so a clear discord region also exists."""
    pattern = np.random.RandomState(0).randn(20)
    series = np.tile(pattern, 15)
    series[150:160] += 6.0
    return series


def _row_major_distance(a, b):
    """Euclidean distance with the squared differences added one at a time over the window
    flattened row-major (time point by time point, dimensions in order), the order
    saxpy.distance documents. Python floats in a plain loop: sum() is compensated since
    Python 3.12, so it would not give a left-to-right sum."""
    total = 0.0
    for x, y in zip(np.ravel(a).tolist(), np.ravel(b).tolist(), strict=True):
        total += (x - y) * (x - y)
    return math.sqrt(total)


def test_brute_force():
    """Test brute force discord discovery."""
    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")
    discords = find_discords_brute_force(dd[0:400], 100, 4)
    assert 3 == len(discords)
    assert 173 == discords[0][0]


def test_discord_distance_precision():
    """Pin the discord distances on real data so a refactor that perturbs the
    distance computation (znorm/early-abandon/min) is caught. Values verified
    against the reference run."""
    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")
    discords = find_discords_brute_force(dd[100:500], 100, 2)
    assert [idx for idx, _ in discords] == [73, 219]
    # atol 1e-9: catches a changed distance computation, not a last-bit change. The
    # literals predate the left-to-right sums (#34), which give 6.198555329625451 and
    # 5.563692399101612, 1.8e-15 below them.
    np.testing.assert_allclose(
        [dist for _, dist in discords],
        [6.198555329625453, 5.563692399101614],
        rtol=0,
        atol=1e-9,
    )


def test_vectorized_brute_force_matches_hotsax_on_full_ecg():
    """The vectorized brute force computes each candidate's *exact* NN distance,
    so on real data it must agree with HOT-SAX (which is also exact) on both the
    discord positions and their distances."""
    from saxpy.hotsax import find_discords_hotsax

    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")
    brute = find_discords_brute_force(dd, 100, num_discords=2)
    hot = find_discords_hotsax(dd, win_size=100, num_discords=2, paa_size=3, alphabet_size=3)
    assert [idx for idx, _ in brute] == [idx for idx, _ in hot] == [430, 318]
    np.testing.assert_allclose([d for _, d in brute], [d for _, d in hot], rtol=0, atol=1e-9)


def test_random_state_is_inert():
    """random_state is kept for backward compatibility but no longer affects the
    result or the search (exact NN is computed for every candidate)."""
    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")
    a = find_discords_brute_force(dd[0:400], 100, 3, random_state=0)
    b = find_discords_brute_force(dd[0:400], 100, 3, random_state=12345)
    c = find_discords_brute_force(dd[0:400], 100, 3, random_state=None)
    assert a == b == c


def test_tie_break_is_deterministic_across_seeds():
    """Regression (audit #16): the unseeded VisitRegistry RNG used to make the
    winning discord index nondeterministic whenever two windows shared the
    maximal nearest-neighbour distance (first-visited-of-the-tied won). The
    deterministic lowest-index tie-break must pin the result regardless of the
    global RNG state -- here the same series yielded 100+ distinct winners
    before the fix."""
    series = _tie_heavy_series()
    results = set()
    for seed in range(8):
        random.seed(seed)
        np.random.seed(seed)
        discords = find_discords_brute_force(series, win_size=20, num_discords=1)
        results.add(tuple((idx, round(float(dist), 9)) for idx, dist in discords))
    assert len(results) == 1


def test_tie_break_prefers_lowest_index():
    """Two bumps of slightly different height on a periodic series: each bump window's
    nearest neighbour is its twin at the other bump, so windows 109 and 209 tie exactly
    at the largest NN distance. The deterministic tie-break must return the lower index
    whatever the visit order."""
    series = np.tile(np.random.RandomState(0).randn(20), 15)
    series[100:110] += 6.0
    series[200:210] += 6.5
    for seed in (0, 7, 99):
        discords = find_discords_brute_force(series, 20, num_discords=1, random_state=seed)
        # abs 1e-12: the test is about the tie-break position; the distance equals the
        # literal's bits on x86-64.
        assert discords == [(109, pytest.approx(0.16708967011302436, abs=1e-12))]


def test_exact_repeats_give_no_discord():
    """With every window repeated exactly, every NN distance is 0.0 and there is no
    discord: brute force and HOT-SAX return [], as jmotif-sax does. Until this change
    brute force returned window 0 at distance 0.0."""
    from saxpy.hotsax import find_discords_hotsax

    series = np.tile(np.random.RandomState(0).randn(20), 15)
    assert find_discords_brute_force(series, 20, num_discords=1) == []
    assert find_discords_hotsax(series, 20, 1, 4, 4, random_state=0) == []


def test_flat_plateaus_give_one_discord():
    """Two near-flat plateaus z-normalize to zero vectors, so after the window that
    straddles the step every remaining window has an exact repeat. jmotif-sax brute
    force and HOT-SAX return the single discord 32 here; brute force used to add
    windows 0 and 10 at distance 0.0."""
    from saxpy.hotsax import find_discords_hotsax

    rng = np.random.default_rng(777)
    series = np.concatenate(
        [5 + 1e-4 * rng.standard_normal(40), 2 + 1e-4 * rng.standard_normal(40)]
    )
    for discords in (
        find_discords_brute_force(series, 10, 3),
        find_discords_hotsax(series, 10, 3, 4, 4, random_state=0),
    ):
        assert [pos for pos, _ in discords] == [32]
        # abs 1e-12: the literal is jmotif-sax's printed distance; saxpy's equals its bits on
        # x86-64, and the test is about the position.
        assert discords[0][1] == pytest.approx(3.16227766016838, abs=1e-12)


def test_no_infinite_distance_discords():
    """Regression (audit #3): when the window is too large for any two
    non-overlapping subsequences to exist (max index gap < win_size), every
    nearest-neighbour distance stays +inf and there is no real discord. The old
    guard `~(np.inf == nn_distance)` was a bitwise-NOT on a Python bool (always
    truthy), so those +inf candidates slipped through as bogus discords. The fix
    `nn_distance < np.inf` must drop them, yielding an empty result.
    """
    series = np.random.RandomState(3).randn(50)
    discords = find_discords_brute_force(series, win_size=30, num_discords=1)
    assert discords == []


def test_brute_force_multidimensional_matches_naive_search():
    """2-D input: the NN distance spans both dimensions. Since 2.0.0 the vectorized
    search summed over time only and kept the smallest single-dimension distance. The
    distances are compared exactly: they must have the bits of a row-major left-to-right sum."""
    from saxpy.znorm import znorm

    x = np.cumsum(np.random.default_rng(4242).standard_normal((150, 2)), axis=0)
    w = 20
    zn = [znorm(x[i : i + w], 0.01) for i in range(len(x) - w + 1)]
    nn = [
        min(_row_major_distance(zn[i], zn[j]) for j in range(len(zn)) if abs(i - j) >= w)
        for i in range(len(zn))
    ]
    excluded, expected = set(), []
    for _ in range(2):
        best = max((i for i in range(len(zn)) if i not in excluded), key=lambda i: (nn[i], -i))
        expected.append((best, nn[best]))
        excluded.update(range(max(0, best - w + 1), best + w))

    assert find_discords_brute_force(x, w, num_discords=2) == expected


def test_nn_distance_is_summed_left_to_right_as_in_jmotif_sax():
    """Issue #32: the NN distances of windows 141, 142 and 143 agree to within one ulp.
    Summed left to right, as jmotif-sax does, 143 is the largest, and jmotif-sax (at commit
    e66ecee) returns it; NumPy's pairwise sum tied the three and returned 141."""
    assert find_discords_brute_force(_tie_heavy_series(), 20, 1) == [(143, 5.552116792197815)]
