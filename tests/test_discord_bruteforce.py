"""Testing brute force discord search implementation."""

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


def test_nn_distance_is_summed_left_to_right_as_in_jmotif_sax():
    """Issue #32: the NN distances of windows 141, 142 and 143 agree to within one ulp.
    Summed left to right, as jmotif-sax does, 143 is the largest, and jmotif-sax (at commit
    e66ecee) returns it; NumPy's pairwise sum tied the three and returned 141."""
    assert find_discords_brute_force(_tie_heavy_series(), 20, 1) == [(143, 5.552116792197815)]
