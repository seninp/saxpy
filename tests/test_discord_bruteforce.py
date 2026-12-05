"""Testing brute force discord search implementation."""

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
    """With every window identical (all NN distances 0.0), the deterministic
    tie-break must return the lowest index, not a random one."""
    series = np.tile(np.random.RandomState(0).randn(20), 15)
    for seed in (0, 7, 99):
        random.seed(seed)
        np.random.seed(seed)
        discords = find_discords_brute_force(series, win_size=20, num_discords=1)
        assert discords[0][0] == 0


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
    search summed over time only and kept the smallest single-dimension distance."""
    from saxpy.znorm import znorm

    x = np.cumsum(np.random.default_rng(4242).standard_normal((150, 2)), axis=0)
    w = 20
    zn = [znorm(x[i : i + w], 0.01) for i in range(len(x) - w + 1)]
    nn = [
        min(float(np.sqrt(np.sum((zn[i] - zn[j]) ** 2))) for j in range(len(zn)) if abs(i - j) >= w)
        for i in range(len(zn))
    ]
    excluded, expected = set(), []
    for _ in range(2):
        best = max((i for i in range(len(zn)) if i not in excluded), key=lambda i: (nn[i], -i))
        expected.append((best, nn[best]))
        excluded.update(range(max(0, best - w + 1), best + w))

    found = find_discords_brute_force(x, w, num_discords=2)
    assert [p for p, _ in found] == [p for p, _ in expected]
    assert [d for _, d in found] == pytest.approx([d for _, d in expected], rel=1e-12)


def test_nn_distance_is_summed_left_to_right_as_in_jmotif_sax():
    """Issue #32: the NN distances of windows 141, 142 and 143 agree to within one ulp.
    Summed left to right, as jmotif-sax does, 143 is the largest, and jmotif-sax (master
    e66ecee) returns it; NumPy's pairwise sum tied the three and returned 141."""
    assert find_discords_brute_force(_tie_heavy_series(), 20, 1) == [(143, 5.552116792197815)]
