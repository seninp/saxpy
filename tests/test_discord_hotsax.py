"""Testing HOTSAX discord search implementation."""

import os

import numpy as np
import pytest

import saxpy.hotsax as hotsax
from saxpy import ecg0606_path
from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax


def test_brute_force():
    """Test HOT-SAX discord discovery."""
    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")

    discords = find_discords_hotsax(dd)
    assert 430 == discords[0][0]
    assert 318 == discords[1][0]

    discords = find_discords_hotsax(dd[0:400], 100, 4)
    assert 3 == len(discords)
    assert 173 == discords[0][0]


def test_agrees_with_brute_force_on_real_data():
    """HOT-SAX and the brute-force reference must find the same discords (same
    indices, same distances within float noise) on real data -- the
    randomised search order changes neither algorithm's result."""
    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")
    hs = find_discords_hotsax(dd[100:500], win_size=100, num_discords=2)
    bf = find_discords_brute_force(dd[100:500], 100, 2)
    assert [idx for idx, _ in hs] == [idx for idx, _ in bf]
    np.testing.assert_allclose(
        [dist for _, dist in hs],
        [dist for _, dist in bf],
        rtol=0,
        atol=1e-9,
    )


def test_the_defaults_are_those_of_the_signature():
    """Window 100, two discords, PAA 3, alphabet 3, threshold 0.01, "unidim"."""
    series = np.genfromtxt(ecg0606_path(), delimiter=",")[100:500]
    explicit = find_discords_hotsax(series, 100, 2, 3, 3, 0.01, "unidim", 0)
    assert find_discords_hotsax(series, random_state=0) == explicit


def test_hotsax_multidimensional_matches_brute_force():
    """2-D input: the NN distance spans both dimensions. Since 2.1.0 the blocked random
    scan summed over time only and kept the smaller single-dimension distance."""
    x = np.cumsum(np.random.default_rng(4242).standard_normal((150, 2)), axis=0)
    found = find_discords_hotsax(x, 20, 2, 4, 4, sax_type="independent", random_state=0)
    assert found == find_discords_brute_force(x, 20, 2)


def test_znorm_threshold_is_forwarded(monkeypatch):
    """Regression (audit #2): find_discords_hotsax used to hardcode
    znorm_threshold=0.01 in its internal sax_via_window call while the distance
    znorms used the caller's value, so the SAX search-order proxy and the
    distance space disagreed for any non-default threshold. The caller's
    threshold must reach sax_via_window unchanged.
    """
    seen = {}
    orig = hotsax.sax_via_window

    def spy(*args, **kwargs):
        seen["znorm_threshold"] = kwargs.get("znorm_threshold")
        return orig(*args, **kwargs)

    monkeypatch.setattr(hotsax, "sax_via_window", spy)

    series = np.random.RandomState(0).randn(200)
    series[100:110] += 8.0
    find_discords_hotsax(series, win_size=30, num_discords=1, znorm_threshold=2.5)

    assert seen["znorm_threshold"] == 2.5


def test_hotsax_distances_are_plain_floats():
    """Every reported distance is a Python float, whichever loop found it (the
    occurrence loop computes np.float64, the blocked random scan float)."""
    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")
    discords = find_discords_hotsax(dd, num_discords=4)
    assert all(type(d) is float for _, d in discords)


def test_nn_distance_is_summed_left_to_right_as_in_jmotif_sax():
    """Issue #32: the NN distances of windows 141, 142 and 143 agree to within one ulp.
    Summed left to right, as jmotif-sax does, 143 is the largest, and jmotif-sax (at commit
    e66ecee) returns it; NumPy's pairwise sum tied the three and returned 141."""
    s = np.tile(np.random.RandomState(0).randn(20), 15)
    s[150:160] += 6.0
    for random_state in (0, 1, 2):
        found = find_discords_hotsax(s, 20, 1, 4, 4, random_state=random_state)
        assert found == [(143, 5.552116792197815)]


# A random walk with one flat stretch, seed 56 of the plateau series used to check the issue #32
# fix against jmotif-sax, made by
#     rng = np.random.default_rng(3056)
#     s = np.cumsum(rng.standard_normal(int(rng.integers(300, 700))))
#     at, ln = int(rng.integers(0, len(s) - 80)), int(rng.integers(30, 80))
#     s[at : at + ln] = s[at]
# and written one repr() per line (432 values). Stored rather than regenerated: NumPy does not
# promise that a Generator gives the same stream in every version.
_PLATEAU_WALK = os.path.join(os.path.dirname(__file__), "plat56.txt")


@pytest.mark.parametrize("random_state", [0, 1, 2])
def test_same_word_distances_are_summed_left_to_right_as_in_jmotif_sax(random_state):
    """Issue #32, HOT-SAX's same-word loop (euclidean() on windows with the candidate's SAX
    word). The three discords' NN distances lie within three ulps, and some are found in that
    loop. jmotif-sax at commit e66ecee returns these windows and bits from both brute force and
    HOT-SAX (w 30, PAA 5, alphabet 5). With np.sum in the same-word loop, the third discord
    becomes 62."""
    with open(_PLATEAU_WALK) as f:
        s = np.array([float(v) for v in f])
    expected = [
        (372, float.fromhex("0x1.5e8add236a590p+2")),
        (92, float.fromhex("0x1.5e8add236a58fp+2")),
        (54, float.fromhex("0x1.5e8add236a58dp+2")),
    ]
    assert find_discords_brute_force(s, 30, 3) == expected
    assert find_discords_hotsax(s, 30, 3, 5, 5, random_state=random_state) == expected


def _small_integer_cases():
    """Series of small integers: many windows lie at exactly the same distance."""
    rng = np.random.default_rng(2)
    rng.integers(0, 3, size=120)
    tiled = np.tile(rng.integers(0, 4, size=6).astype(float), 20)
    tiled[rng.integers(0, 120)] += 1.0
    integers = np.random.default_rng(4).integers(0, 3, size=120).astype(float)
    return [(tiled, 12, 3), (integers, 8, 4)]


@pytest.mark.parametrize("case", range(2))
def test_equal_distance_does_not_abandon(case):
    """A candidate is abandoned only on a distance strictly below the best so far. On equal
    distances, abandoning too would leave a candidate with a smaller true NN distance tied
    with the best and let it win on its lower index ((0, 0.649) and (12, 0.649) on the
    tiled series, where brute force gives (7, 0.649) alone)."""
    series, win, paa = _small_integer_cases()[case]
    expected = find_discords_brute_force(series, win, 3)
    assert find_discords_hotsax(series, win, 3, paa, 3, random_state=0) == expected
