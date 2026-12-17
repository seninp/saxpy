"""A grammar-rule interval is an RRA candidate only if an interval of its length starts
outside its exclusion zone (ruling 36).

Without one, its nearest neighbour is a shorter or longer interval resampled to its length,
at a distance the resampling made up. On a periodic series the longest rule interval was
reported. Zero-coverage runs stay candidates; every interval stays a neighbour.
"""

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.rra import find_discords_rra

SINE = np.sin(2 * np.pi * np.arange(600) / 50)


def test_periodic_sine():
    """Before: [203, 452) at 0.14177, the longest rule interval, with no interval of length
    249 outside its zone. Now [0, 51), whose closest interval of length 51 outside its zone,
    [301, 352), is one sample out of phase. jmotif-R gives the same.

    The distance is pinned to a relative 1e-12, not to its bits. With NumPy 1.22.0, GitHub's
    x86-64 ubuntu-latest runner gives 0.01792220340953869, two ulps above the pinned value;
    arm64 and an x86-64 CPU without AVX-512 give the pinned value. NumPy 1.22 computes float64
    ``np.sin`` with Intel SVML (within 4 ulps) on CPUs with AVX512_SKX, so ``SINE`` itself can
    differ there; the runner's CPU flags were not checked."""
    found = find_discords_rra(SINE, 50, 4, 4, "none", 0.01, 3)
    assert [(d.start, d.end) for d in found] == [(0, 51)]
    assert found[0].nn_distance == pytest.approx(0.017922203409538682, rel=1e-12)


def _intervals(monkeypatch, x, *args):
    seen = {}
    orig = rra._find_best_rra_discord

    def capture(series, win_size, grammar, indexes, intervals, global_visited, *a, **k):
        if not global_visited:
            seen["intervals"] = [(iv.rule_id, iv.start, iv.end, iv.candidate) for iv in intervals]
        return orig(series, win_size, grammar, indexes, intervals, global_visited, *a, **k)

    monkeypatch.setattr(rra, "_find_best_rra_discord", capture)
    return find_discords_rra(x, *args), seen["intervals"]


def _has_twin(start, end, intervals):
    length = end - start
    return any(
        e - s == length and not max(0, start - length) <= s < end for _, s, e, _ in intervals
    )


def test_candidates_are_rule_intervals_with_a_twin_or_zero_runs(monkeypatch):
    found, intervals = _intervals(monkeypatch, SINE, 50, 4, 4, "none", 0.01, 1)
    for rule_id, start, end, candidate in intervals:
        assert candidate == (rule_id == -1 or _has_twin(start, end, intervals))
    assert any(not c for *_, c in intervals)


def test_reported_rule_intervals_have_a_twin(monkeypatch):
    """On 20 walks with 'mindist' (rule occurrences differ in length), every reported rule
    interval has an interval of its length outside its zone."""
    for seed in range(20):
        x = np.random.default_rng(seed).standard_normal(300).cumsum()
        found, intervals = _intervals(monkeypatch, x, 30, 4, 4, "mindist", 0.01, 3)
        for d in found:
            assert d.rule_id == -1 or _has_twin(d.start, d.end, intervals)


def test_zero_coverage_runs_stay_candidates():
    """A run no rule covers has no twin of its length, and it is still reported: the walk
    below has an uncovered run at the end, which is the top discord."""
    x = np.random.default_rng(37).standard_normal(300).cumsum()
    found = find_discords_rra(x, 30, 4, 4, "mindist", 0.01, 1)
    assert [(d.rule_id, d.start, d.end) for d in found] == [(-1, 287, 300)]


def test_a_twin_starting_at_the_zone_end_counts(monkeypatch):
    """The zone [start - length, end) is half-open: an interval of the same length that
    starts at ``end`` is outside it. Walk 111 (n 160, w 8, PAA 3, alphabet 3, "exact") has
    a rule interval [22, 40) whose only such twin starts at 40."""
    x = np.random.default_rng(111).standard_normal(160).cumsum()
    _, intervals = _intervals(monkeypatch, x, 8, 3, 3, "exact", 0.01, 3)
    ((rule_id, _, _, candidate),) = [iv for iv in intervals if iv[1:3] == (22, 40)]
    assert rule_id != -1
    twins = [s for _, s, e, _ in intervals if e - s == 18 and not 4 <= s < 40]
    assert twins == [40]
    assert candidate
