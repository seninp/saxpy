"""Testing the RRA (Rare Rule Anomaly) discord discovery implementation.

Argument checks, the span cache, PAA and the distance against jmotif and GrammarViz, the
conformance spans on ecg0606, and the tie rule against GrammarViz and jmotif-R.
"""

import math
import os

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.rra import _normalized_distance, _paa2, find_discords_rra

ECG = os.path.join(os.path.dirname(__file__), os.pardir, "data", "ecg0606_1.csv")


def _ecg():
    return np.genfromtxt(ECG, delimiter=",")


def test_rra_rejects_window_too_large():
    with pytest.raises(ValueError):
        find_discords_rra(np.zeros(50), win_size=100)


@pytest.mark.parametrize("budget", [0, None])
def test_rra_span_cache_budget_does_not_change_results(budget):
    """Disabled (0) and unlimited (None) caches must give exactly the default's discords
    and NN distances."""
    ecg = _ecg()
    ref = find_discords_rra(ecg, 100, 4, 4, num_discords=3)
    got = find_discords_rra(ecg, 100, 4, 4, num_discords=3, span_cache_mb=budget)
    assert got == ref


def test_rra_checks_the_span_cache_budget():
    """Issue #69: NaN raises as a negative value does; inf and an int beyond float range
    are budgets, as in 2.5.0."""
    for budget in (-1, float("nan"), np.float32("nan")):
        with pytest.raises(ValueError, match="span_cache_mb must be >= 0 or None"):
            find_discords_rra(_ecg(), 100, 4, 4, span_cache_mb=budget)
    ref = find_discords_rra(_ecg(), 100, 4, 4)
    for budget in (float("inf"), 10**400):
        assert find_discords_rra(_ecg(), 100, 4, 4, span_cache_mb=budget) == ref


def test_paa2_matches_reference():
    """_paa2 fractional-boundary PAA, pinned against jmotif C++ output."""
    # atol 1e-12: the literals are the C++ output; saxpy.paa gives 4.000000000000001 and
    # 6.285714285714285, one ulp away.
    np.testing.assert_allclose(
        _paa2([1, 2, 3, 4, 5, 6, 7], 3),
        [1.7142857142857142, 4.0, 6.285714285714286],
        rtol=0,
        atol=1e-12,
    )
    # paa_num == len is the identity.
    np.testing.assert_array_equal(_paa2([3.0, 1.0, 4.0], 3), [3.0, 1.0, 4.0])


def test_rra_tier_b_exact_span_w100_seed0():
    """Tier-B exact span on ecg0606 (conformance rra_ecg_top_region, seed=0). Java's
    conformance driver reports the same span; saxpy gave (430, 531) before RePair
    substituted left to right."""
    top = find_discords_rra(_ecg(), 100, 4, 4, num_discords=1, random_state=0)[0]
    assert (top.start, top.end) == (431, 532)
    # Exact: the pin is the value's bits (0x1.b005d42a4b9fcp-5); a last-bit change fails.
    assert top.nn_distance == 0.052737154374302236


def test_rra_tier_b_exact_span_w120_seed0():
    """Tier-B exact span on ecg0606 (conformance rra_ecg_top_region_w120, seed=0)."""
    top = find_discords_rra(_ecg(), 120, 4, 4, num_discords=1, random_state=0)[0]
    assert (top.start, top.end) == (430, 551)
    # Exact: the pin is the value's bits (0x1.811fd268cb251p-5); a last-bit change fails.
    assert top.nn_distance == 0.04701224418235895


def test_normalized_distance_is_summed_left_to_right_as_in_grammarviz():
    """GrammarViz RRA sums the squared differences left to right, takes the root, then
    divides by the length; NumPy's dot product adds in another order (issue #32)."""
    from saxpy.rra import _span_znorm

    series = np.cumsum(np.random.default_rng(32).standard_normal(2000))
    rng = np.random.default_rng(7)
    n_dot_differs = 0
    for _ in range(300):
        len1, len2 = (int(v) for v in rng.integers(5, 200, size=2))
        s1, s2 = (int(v) for v in rng.integers(0, 1800, size=2))
        n = min(len1, len2)
        za = _span_znorm(series, s1, s1 + len1, n, 0.01, None).tolist()
        zb = _span_znorm(series, s2, s2 + len2, n, 0.01, None).tolist()
        s = 0.0
        for x, y in zip(za, zb, strict=True):
            s += (x - y) * (x - y)
        expected = math.sqrt(s) / n
        assert _normalized_distance(s1, s1 + len1, s2, s2 + len2, series) == expected
        d = np.subtract(za, zb)
        n_dot_differs += float(np.sqrt(np.dot(d, d)) / n) != expected
    assert n_dot_differs > 0


# Expected values from jmotif-R master d6d02db (RePair) and GrammarViz 2d00ae8 with jmotif-gi
# 2.2.0 (Sequitur), 2026-12-21, on default_rng(seed)'s 300-point walk, threshold 0.01.
# GrammarViz numbers its stretches -1, -2, ...; they are -1 here.
# - Seed 27, window 15, PAA 3, alphabet 5, MINDIST: the second and third discords tie, and the
#   stretch [277, 300) is reached after the rule interval [102, 124). saxpy master b2dead9 ranked
#   the rule interval first.
# - Seed 2, window 20, PAA 3, alphabet 3, MINDIST: the first two tie, and the stretch [0, 54) is
#   reached after the rule interval [191, 223); the fourth and fifth are two tied stretches,
#   which stay in candidate order.
# - Seed 12, window 10, PAA 3, alphabet 3, MINDIST: the second and third tie, and the stretch
#   [264, 272) is reached before the rule interval [144, 161); it stays first.
# - Seed 393, window 10, PAA 4, alphabet 4, EXACT: no tie. The fifth discord is the rule interval
#   [209, 220); the search abandons the stretch [69, 73) at a neighbour 2.8e-7 nearer than that
#   discord's nn distance (the stretch's own nn distance is 0.032).
S27 = [(148, 170), (277, 300), (102, 124)]
D27 = ["0x1.f875a27477014p-3"] + ["0x1.633a28593d169p-3"] * 2
S2 = [(0, 54), (191, 223), (112, 144), (144, 177), (223, 272)]
D2 = ["0x1.716b54b5590b3p-3"] * 2 + ["0x1.6d8bc491a25a6p-3"] + ["0x1.208d16f2ef5a4p-3"] * 2
T12 = "0x1.9f5041aee05cdp-3"
S393 = [(25, 37), (83, 95), (51, 62), (178, 189), (209, 220)]
D393 = ["0x1.0cca1a898a9edp-2", "0x1.091f6e477a979p-2", "0x1.e8d76852ff774p-3"]
D393 += ["0x1.9ef0d55dfe99cp-3", "0x1.74ac49bb6e500p-3"]
TIES = [
    pytest.param((27, 15, 3, 5, "mindist", "repair"), [7, -1, 1], S27, D27, id="27-repair"),
    pytest.param((27, 15, 3, 5, "mindist", "sequitur"), [5, -1, 3], S27, D27, id="27-sequitur"),
    pytest.param((2, 20, 3, 3, "mindist", "repair"), [-1, 1, 1, -1, -1], S2, D2, id="2-repair"),
    pytest.param((2, 20, 3, 3, "mindist", "sequitur"), [-1, 2, 2, -1, -1], S2, D2, id="2-sequitur"),
    pytest.param(
        (12, 10, 3, 3, "mindist", "repair"),
        [-1, -1, 1],
        [(25, 46), (264, 272), (144, 161)],
        ["0x1.e27c6fe3154afp-3", T12, T12],
        id="12-repair",
    ),
    pytest.param(
        (12, 10, 3, 3, "mindist", "sequitur"),
        [-1, -1, 7],
        [(25, 30), (264, 272), (144, 161)],
        ["0x1.562918fa5a0fdp-2", T12, T12],
        id="12-sequitur",
    ),
    pytest.param(
        (393, 10, 4, 4, "exact", "sequitur"),
        [4, 4, 6, 20, 22],
        S393,
        D393,
        id="393-sequitur",
    ),
]


@pytest.mark.parametrize("setting, rules, spans, distances", TIES)
def test_rra_ranks_an_uncovered_stretch_first_on_an_exact_tie(setting, rules, spans, distances):
    seed, win_size, paa_size, alphabet_size, nr_strategy, grammar = setting
    walk = np.random.default_rng(seed).standard_normal(300).cumsum()
    found = find_discords_rra(
        walk, win_size, paa_size, alphabet_size, nr_strategy, 0.01, len(rules), grammar=grammar
    )
    assert [d.rule_id for d in found] == rules
    assert [(d.start, d.end) for d in found] == spans
    assert [d.nn_distance.hex() for d in found] == distances


# Not ties, on walks of steps in {-0.3, ..., 0.3}; GrammarViz 2d00ae8 (seed 127) and jmotif-R
# d6d02db (seed 134) give the same discords.
# - Seed 127: the stretch [159, 164) is 5 ulp nearer than the rule interval [261, 272).
# - Seed 134: the stretch [52, 55), not among the three discords, is 29 ulp nearer than the
#   third, the rule interval [264, 281).
NEAR = [
    pytest.param(
        (127, 10, 4, 4, "none", "sequitur"),
        [26, -1],
        [(261, 272), (159, 164)],
        ["0x1.5da5c230e6cc7p-2", "0x1.5da5c230e6cc2p-2"],
        id="127-sequitur",
    ),
    pytest.param(
        (134, 10, 3, 3, "mindist", "repair"),
        [8, 8, 2],
        [(174, 191), (231, 247), (264, 281)],
        ["0x1.97aa6784d7c89p-3", "0x1.887fd7c98c678p-3", "0x1.330d7426aa3ccp-3"],
        id="134-repair",
    ),
]


@pytest.mark.parametrize("setting, rules, spans, distances", NEAR)
def test_rra_near_tie_keeps_the_rule_interval_first(setting, rules, spans, distances):
    seed, win_size, paa_size, alphabet_size, nr_strategy, grammar = setting
    walk = (np.random.default_rng(seed).integers(-3, 4, 300) * 0.1).cumsum()
    found = find_discords_rra(
        walk, win_size, paa_size, alphabet_size, nr_strategy, 0.01, len(rules), grammar=grammar
    )
    assert [d.rule_id for d in found] == rules
    assert [(d.start, d.end) for d in found] == spans
    assert [d.nn_distance.hex() for d in found] == distances


def test_span_cache_returns_what_it_stored_and_keeps_the_first():
    cache = rra._SpanCache(10**6)
    first, second = np.zeros(4), np.ones(4)
    assert cache.get("k") is None
    cache.add("k", first)
    cache.add("k", second)
    assert cache.get("k") is first


def test_span_cache_stops_storing_at_its_budget():
    entry = np.zeros(10).nbytes + rra._SpanCache._ENTRY_OVERHEAD
    cache = rra._SpanCache(2 * entry)
    for key in range(3):
        cache.put(key, np.zeros(10))
    assert (list(cache.spans), cache.used) == ([0, 1], 2 * entry)
