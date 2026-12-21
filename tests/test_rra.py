"""Testing the RRA (Rare Rule Anomaly) discord discovery implementation.

The reference C++ discord region (start=398, end=499 on ecg0606, covering the
known anomaly near position 420) is the golden target. RRA's grammar rule
numbering and random search order are not portable, so the tests assert the
structural result -- the top discord covers the anomaly region, and RRA agrees
with HOT-SAX on that region -- rather than exact start/end indices.
"""

import math
import os

import numpy as np
import pytest

from saxpy.hotsax import find_discords_hotsax
from saxpy.rra import RRADiscord, _normalized_distance, _paa2, find_discords_rra

ECG = os.path.join(os.path.dirname(__file__), os.pardir, "data", "ecg0606_1.csv")


def _ecg():
    return np.genfromtxt(ECG, delimiter=",")


def _overlap(s1, e1, s2, e2):
    return max(0, min(e1, e2) - max(s1, s2))


def test_rra_finds_ecg_anomaly():
    """The top discord must cover the known ecg0606 anomaly near position 430.

    With z-normalized RRA distance (matching HOT-SAX and the canonical jMotif
    GrammarViz RRA), the top discord is the variable-length region beginning at
    the anomaly (~430), mirroring the saxpy HOT-SAX result (pos 430)."""
    discords = find_discords_rra(_ecg(), 100, 4, 4, num_discords=4)
    assert len(discords) >= 1
    top = discords[0]
    # The discord spans the anomaly: it overlaps the HOT-SAX window [430, 530) by at
    # least half (jmotif-conformance tier B). Java GI's RePair puts it at [431, 532).
    assert _overlap(top.start, top.end, 430, 530) >= 50


def test_rra_agrees_with_hotsax_region():
    """RRA and HOT-SAX must identify the same primary anomaly region -- an
    independent cross-check between two different discord algorithms. RRA's span
    starts one point after HOT-SAX's window (431 against 430), as in Java, so the test
    asks for an overlap of at least half the window, as jmotif-conformance does."""
    ecg = _ecg()
    rra = find_discords_rra(ecg, 100, 4, 4, num_discords=1)
    hot = find_discords_hotsax(ecg, win_size=100, num_discords=1, paa_size=4, alphabet_size=4)
    assert _overlap(rra[0].start, rra[0].end, hot[0][0], hot[0][0] + 100) >= 50


def test_rra_is_deterministic():
    """Seeded internally, so repeated calls give identical discords."""
    ecg = _ecg()
    a = find_discords_rra(ecg, 100, 4, 4, num_discords=3)
    b = find_discords_rra(ecg, 100, 4, 4, num_discords=3)
    assert [(d.start, d.end) for d in a] == [(d.start, d.end) for d in b]


def test_rra_discords_are_disjoint():
    """Reported discords must not overlap (mutual exclusion via global visited)."""
    discords = find_discords_rra(_ecg(), 100, 4, 4, num_discords=4)
    spans = sorted((d.start, d.end) for d in discords)
    for (_, e1), (s2, _) in zip(spans, spans[1:], strict=False):
        assert e1 <= s2  # no overlap


def test_rra_returns_rradiscord_records():
    discords = find_discords_rra(_ecg(), 100, 4, 4, num_discords=1)
    assert isinstance(discords[0], RRADiscord)
    d = discords[0]
    assert d.length == d.end - d.start
    assert d.nn_distance > 0


def test_rra_rejects_window_too_large():
    with pytest.raises(ValueError):
        find_discords_rra(np.zeros(50), win_size=100)


@pytest.mark.parametrize("budget", [0, 0.05, 1, None])
def test_rra_span_cache_budget_does_not_change_results(budget):
    """Disabled (0), a budget that fills mid-search (0.05 MiB), a small one and an
    unlimited cache must all give exactly the default's discords and NN distances."""
    ecg = _ecg()
    ref = find_discords_rra(ecg, 100, 4, 4, num_discords=3)
    got = find_discords_rra(ecg, 100, 4, 4, num_discords=3, span_cache_mb=budget)
    assert got == ref


def test_rra_rejects_negative_span_cache_budget():
    with pytest.raises(ValueError):
        find_discords_rra(_ecg(), 100, 4, 4, span_cache_mb=-1)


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


def test_paa2_equals_saxpy_paa():
    """_paa2 IS saxpy.paa -- both are overlap-weighted fractional-boundary PAA.

    RRA's _paa2 used to carry its own loop (a port of the C++ _paa2) that, before
    the C++ snapped the final break to ``len``, dropped the last sample when
    ``len/paa_num`` rounded just past an integer. That bug was the *only* reason
    _paa2 ever differed from saxpy.paa; the predecessor test pinned the bug. _paa2
    now delegates to saxpy.paa, so this pins that they agree, including on the
    non-divisible 29->7 case whose mid-sample boundaries exercise the fraction.
    """
    from saxpy.paa import paa

    series = np.random.RandomState(1).randn(29)
    np.testing.assert_allclose(_paa2(list(series), 7), paa(list(series), 7), atol=1e-12)
    # Pinned against jmotif's C++ paa() (== _paa2 with the boundary fix).
    # abs 1e-5: the C++ value is printed to 6 digits (saxpy gives -0.4541749393373129).
    assert _paa2(list(series), 7)[-1] == pytest.approx(-0.454175, abs=1e-5)


def test_normalized_distance_znorms_operands():
    """Equal-length spans are z-normalized before the Euclidean / count.

    Two spans that are identical up to scale+offset have the SAME z-normalized
    shape, so their normalized distance is ~0 -- the whole point of z-norming
    (detect shape anomalies, not amplitude). [10,20,30] and [1,2,3] are both the
    linear ramp; raw distance would be large, z-normed distance is zero."""
    series = np.array([10.0, 20.0, 30.0, 1.0, 2.0, 3.0])
    # abs 1e-12: the two ramps z-normalize to the same values only up to rounding (the
    # distance is 0.0 on x86-64; the test is about shape, not bits).
    assert _normalized_distance(0, 3, 3, 6, series) == pytest.approx(0.0, abs=1e-12)


def test_normalized_distance_differs_for_different_shapes():
    """Different shapes give a positive z-normed distance."""
    series = np.array([1.0, 2.0, 3.0, 3.0, 1.0, 2.0])
    d = _normalized_distance(0, 3, 3, 6, series)
    assert d > 0 and np.isfinite(d)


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


def test_rra_w150_p7_a4_no_zero_gap_top():
    """w150/p7/a4: min_uncovered=7 filters sub-PAA zero gaps; top is a grammar rule."""
    top = find_discords_rra(_ecg(), 150, 7, 4, num_discords=1, random_state=0)[0]
    assert (top.start, top.end) == (1010, 1175)
    assert top.rule_id != -1
    assert top.length >= 7
    assert top.nn_distance > 0


def test_normalized_distance_is_symmetric_in_length_handling():
    """Unequal lengths use _paa2 on the longer; result is finite and >= 0."""
    series = np.linspace(0, 1, 20)
    d = _normalized_distance(0, 4, 5, 13, series)
    assert d >= 0 and np.isfinite(d)


def _walk(seed, n=300):
    return np.cumsum(np.random.default_rng(seed).standard_normal(n))


def _record_search(monkeypatch):
    """Record the candidate intervals of the first search and every span pair whose distance
    is computed, including the pairs of a block past the point where the scan stops."""
    import saxpy.rra as rra

    seen = {"intervals": None, "pairs": []}
    find, dist, block = rra._find_best_rra_discord, rra._normalized_distance, rra._block_distances

    def find_rec(series, win_size, grammar, indexes, intervals, *args, **kwargs):
        if seen["intervals"] is None:
            seen["intervals"] = [(iv.rule_id, iv.start, iv.end) for iv in intervals]
        return find(series, win_size, grammar, indexes, intervals, *args, **kwargs)

    def dist_rec(start1, end1, start2, end2, *args, **kwargs):
        seen["pairs"].append((start1, end1, start2, end2))
        return dist(start1, end1, start2, end2, *args, **kwargs)

    def block_rec(series, c_start, c_end, c_znorm, spans, *args):
        seen["pairs"].extend((c_start, c_end, s, e) for s, e in spans)
        return block(series, c_start, c_end, c_znorm, spans, *args)

    monkeypatch.setattr(rra, "_find_best_rra_discord", find_rec)
    monkeypatch.setattr(rra, "_normalized_distance", dist_rec)
    monkeypatch.setattr(rra, "_block_distances", block_rec)
    return seen


def _uncovered_runs(intervals, n, min_len, win_size):
    """Zero-coverage runs rebuilt from the rule intervals: an interior run needs min_len
    points, a run that touches either end max(min_len, win_size) (ruling 2026-12-15)."""
    coverage = np.zeros(n, dtype=int)
    for rule_id, start, end in intervals:
        if rule_id != -1:
            coverage[start:end] += 1
    runs, start = [], None
    for i, c in enumerate(list(coverage) + [1]):  # the 1 at i == n closes a run at the end
        if c == 0 and start is None:
            start = i
        elif c > 0 and start is not None:
            at_end = start == 0 or i == n
            if i - start >= (max(min_len, win_size) if at_end else min_len):
                runs.append((start, i))
            start = None
    return runs


@pytest.mark.parametrize("nr_strategy", ["none", "exact", "mindist"])
def test_rra_compares_zero_coverage_runs_at_their_spans(monkeypatch, nr_strategy):
    """Rule -1 intervals hold series positions; RRA must compare them as stored.

    They used to be read through the token index map: under "exact" and "mindist"
    that raised IndexError or compared unrelated spans, and under "none" it compared
    a zero-coverage run (s, e) as (s, e + win_size)."""
    seen = _record_search(monkeypatch)
    zero_candidates_compared = 0
    for seed in range(5000, 5015):
        for win, paa, alpha in [(30, 4, 4), (10, 5, 6)]:
            seen["intervals"], seen["pairs"] = None, []
            find_discords_rra(_walk(seed), win, paa, alpha, nr_strategy=nr_strategy)
            spans = {(s, e) for _, s, e in seen["intervals"] or []}
            zero = {(s, e) for r, s, e in seen["intervals"] or [] if r == -1}
            for start1, end1, start2, end2 in seen["pairs"]:
                assert (start1, end1) in spans
                assert (start2, end2) in spans, (seed, win, (start2, end2))
                zero_candidates_compared += (start1, end1) in zero and len(zero) > 1
    assert zero_candidates_compared > 0  # the zero-coverage path ran


def test_rra_keeps_uncovered_run_at_series_end(monkeypatch):
    """A zero-coverage run that reaches the last point is a candidate if it is at least a
    window long, like one at the start."""
    seen = _record_search(monkeypatch)
    find_discords_rra(_walk(5025), 10, 5, 6, num_discords=1)
    assert (-1, 290, 300) in seen["intervals"]  # one window long: the shortest kept at an end
    for seed in range(5000, 5015):
        for win, paa, alpha in [(30, 4, 4), (10, 5, 6)]:
            seen["intervals"] = None
            find_discords_rra(_walk(seed), win, paa, alpha, num_discords=1)
            if seen["intervals"] is None:
                continue  # nothing covered at all: see the next test
            zero = [(s, e) for r, s, e in seen["intervals"] if r == -1]
            assert zero == _uncovered_runs(seen["intervals"], 300, max(2, paa), win)


def test_rra_series_without_rules_has_one_candidate_and_no_discord(monkeypatch):
    """When no rule covers any point, the whole series is one zero-coverage run. It has
    no neighbour outside its own exclusion zone, so RRA reports no discord."""
    seen = _record_search(monkeypatch)
    assert find_discords_rra(_walk(5007), 10, 5, 6, num_discords=1) == []
    assert seen["intervals"] == [(-1, 0, 300)]


def test_rra_never_reports_infinite_nn_distance():
    """A candidate whose exclusion zone covers every other start has no NN distance
    (it stayed inf and won); it must be skipped, as GrammarViz does."""
    for seed in range(40):
        for d in find_discords_rra(_walk(seed, 35), 20, 4, 4, num_discords=3):
            assert np.isfinite(d.nn_distance), (seed, d)
            assert d.nn_distance > 0


def test_rra_stops_at_zero_nn_distance():
    """On an exactly repeated pattern every candidate has an exact repeat (NN distance 0),
    which is not a discord. Before ruling 36 one long rule interval with no interval of its
    length outside its zone was reported first, at a distance resampling made up."""
    pattern = np.cumsum(np.random.default_rng(1).standard_normal(50))
    assert find_discords_rra(np.tile(pattern, 6), 20, 4, 4, num_discords=3) == []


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
