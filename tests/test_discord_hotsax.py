"""Testing HOTSAX discord search implementation."""

import math
import os
import random

import numpy as np
import pytest

import saxpy.hotsax as hotsax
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


def test_discord_distance_precision():
    """Pin HOT-SAX discord distances on real data (audit follow-up): a refactor
    that perturbs the distance/early-abandon path is caught here."""
    dd = np.genfromtxt("data/ecg0606_1.csv", delimiter=",")
    discords = find_discords_hotsax(dd)
    assert [idx for idx, _ in discords] == [430, 318]
    # atol 1e-9: catches a changed distance computation, not a last-bit change. The
    # literals predate the left-to-right sums (#34), which give 5.2790800061718395 and
    # 4.175756357308694, 8.9e-16 away.
    np.testing.assert_allclose(
        [dist for _, dist in discords],
        [5.279080006171839, 4.175756357308695],
        rtol=0,
        atol=1e-9,
    )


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


def test_result_is_deterministic_across_seeds():
    """Regression (audit #16): np.random.permutation in the random-search phase
    is unseeded, but the deterministic lowest-index tie-break must keep the
    reported discords stable across RNG states even on tie-heavy data."""
    pattern = np.random.RandomState(0).randn(20)
    series = np.tile(pattern, 15)
    series[150:160] += 6.0
    results = set()
    for seed in range(8):
        random.seed(seed)
        np.random.seed(seed)
        discords = find_discords_hotsax(series, win_size=20, num_discords=1)
        results.add(tuple((idx, round(float(dist), 9)) for idx, dist in discords))
    assert len(results) == 1


def test_param_order_matches_sax_via_window():
    """Regression (audit #31): find_discords_hotsax used to order its size
    params (alphabet_size, paa_size) -- the reverse of sax_via_window
    (paa_size, alphabet_size) -- a silent footgun for positional callers. The
    signature is now (..., paa_size, alphabet_size, ...). Passing them
    positionally must bind paa_size then alphabet_size, matching the keyword
    call."""
    import inspect

    params = list(inspect.signature(find_discords_hotsax).parameters)
    assert params.index("paa_size") < params.index("alphabet_size")

    series = np.random.RandomState(0).randn(300)
    series[100:130] += 8.0
    positional = find_discords_hotsax(series, 30, 1, 4, 5)  # paa_size=4, alphabet_size=5
    keyword = find_discords_hotsax(series, win_size=30, num_discords=1, paa_size=4, alphabet_size=5)
    assert positional == keyword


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


def _row_major_distance(a, b):
    """Euclidean distance with the squared differences added one at a time over the window
    flattened row-major (time point by time point, dimensions in order), the order
    saxpy.distance documents. Python floats in a plain loop: sum() is compensated since
    Python 3.12, so it would not give a left-to-right sum."""
    total = 0.0
    for x, y in zip(np.ravel(a).tolist(), np.ravel(b).tolist(), strict=True):
        total += (x - y) * (x - y)
    return math.sqrt(total)


def _naive_discords(series, win_size, num_discords, znorm_threshold=0.01):
    """Exhaustive discord search: every window against every non-overlapping window,
    Euclidean distance over the whole (win_size, dims) z-normalized window, summed row-major
    left to right."""
    from saxpy.znorm import znorm

    zn = [
        znorm(series[i : i + win_size], znorm_threshold) for i in range(len(series) - win_size + 1)
    ]
    nn = [
        min(_row_major_distance(zn[i], zn[j]) for j in range(len(zn)) if abs(i - j) >= win_size)
        for i in range(len(zn))
    ]
    excluded, found = set(), []
    while len(found) < num_discords:
        best = max((i for i in range(len(zn)) if i not in excluded), key=lambda i: (nn[i], -i))
        found.append((best, nn[best]))
        excluded.update(range(max(0, best - win_size + 1), best + win_size))
    return found


def test_hotsax_multidimensional_matches_naive_search():
    """2-D input: the NN distance spans both dimensions. Since 2.1.0 the blocked random
    scan summed over time only and kept the smaller single-dimension distance. The
    distances are compared exactly: they must have the bits of a row-major left-to-right sum."""
    x = np.cumsum(np.random.default_rng(4242).standard_normal((150, 2)), axis=0)
    expected = _naive_discords(x, 20, 2)
    for sax_type in ("independent", "repeat"):
        for random_state in (0, 1):
            found = find_discords_hotsax(
                x, 20, 2, 4, 4, sax_type=sax_type, random_state=random_state
            )
            assert found == expected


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
