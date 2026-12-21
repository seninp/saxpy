"""RRA tests a neighbour against the candidate's exclusion zone, not against the starts it
has already compared (ruling 28).

After comparing a same-rule occurrence, RRA used to skip every interval that starts where
that occurrence starts, including intervals of other rules and other lengths, so it could
miss a candidate's true nearest neighbour, overstate its NN distance and report the wrong
discord. jmotif-R had the same defect: on R's set.seed(1..100) random walks the top discord
differed from an exhaustive search in the same 5 walks in both. The oracle here is that
exhaustive search over RRA's own candidate intervals.
"""

from pathlib import Path

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.rra import find_discords_rra


def _walk(seed, n=200):
    return np.random.default_rng(seed).standard_normal(n).cumsum()


def _candidates(monkeypatch, x, *args):
    """RRA's discords and its candidate intervals (start, end), captured on the first round."""
    seen = {}
    orig = rra._find_best_rra_discord

    def capture(series, win_size, grammar, indexes, intervals, global_visited, *a, **k):
        if not global_visited:
            seen["intervals"] = [(iv.start, iv.end) for iv in intervals]
        return orig(series, win_size, grammar, indexes, intervals, global_visited, *a, **k)

    monkeypatch.setattr(rra, "_find_best_rra_discord", capture)
    found = find_discords_rra(x, *args)
    return found, seen["intervals"]


def _exhaustive_top(x, intervals):
    """The candidate with the largest NN distance; the NN of (s, e) runs over every interval
    whose start lies outside [max(0, s - (e - s)), e)."""
    best, best_iv, n_best = -1.0, None, 0
    for cs, ce in dict.fromkeys(intervals):
        lo = max(0, cs - (ce - cs))
        nn = min(
            (rra._normalized_distance(cs, ce, s, e, x) for s, e in intervals if not lo <= s < ce),
            default=np.inf,
        )
        if nn == best:
            n_best += 1
        elif np.isfinite(nn) and nn > best:
            best, best_iv, n_best = nn, (cs, ce), 1
    return best_iv, best, n_best


def _exhaustive(x, intervals, k):
    """k discords: each round, the candidate with the largest NN distance among those whose
    start lies outside every earlier discord's zone. Returns (start, end, nn, n_tied)."""
    nn = {}
    for cs, ce in dict.fromkeys(intervals):
        lo = max(0, cs - (ce - cs))
        nn[(cs, ce)] = min(
            (rra._normalized_distance(cs, ce, s, e, x) for s, e in intervals if not lo <= s < ce),
            default=np.inf,
        )
    taken, found = set(), []
    for _ in range(k):
        cands = {c: v for c, v in nn.items() if c[0] not in taken and np.isfinite(v)}
        best = max(cands.values())
        tied = [c for c, v in cands.items() if v == best]
        found.append((*tied[0], best, len(tied)))
        taken.update(range(max(0, tied[0][0] - (tied[0][1] - tied[0][0])), tied[0][1]))
    return found


@pytest.mark.parametrize("seed, nr", [(3, "none"), (90, "mindist"), (14, "none")])
def test_three_discords_equal_exhaustive_search(monkeypatch, seed, nr):
    """Also pins the zone itself: [start - length, end), neither win_size wide nor one
    point short at the end."""
    x = _walk(seed, 300)
    found, intervals = _candidates(monkeypatch, x, 30, 4, 4, nr, 0.01, 3)
    ref = _exhaustive(x, intervals, 3)
    assert all(t[3] == 1 for t in ref)
    assert [(d.start, d.end, d.nn_distance) for d in found] == [t[:3] for t in ref]


def test_tie_goes_to_the_first_candidate():
    """[55, 89) and [139, 171), both rule intervals, are each other's nearest neighbour, at
    the same distance; the first in RRA's candidate order is reported first, and the other
    next."""
    found = find_discords_rra(_walk(5, 300), 30, 4, 4, "exact", 0.01, 3)
    assert [(d.start, d.end) for d in found] == [(263, 297), (55, 89), (139, 171)]
    assert found[1].nn_distance == found[2].nn_distance


def test_walk_one_top_discord():
    """Before: (95, 116) at 0.224115; its true NN distance is smaller, because an interval
    sharing a start with a same-rule occurrence was skipped."""
    (d,) = find_discords_rra(_walk(1), 20, 3, 3, "none", 0.01, 1)
    assert (d.start, d.end) == (172, 193)
    # abs 1e-6: the literal has 6 digits (0.22289237954882712); the old value is 1.2e-3 away.
    assert d.nn_distance == pytest.approx(0.222892, abs=1e-6)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6, 99])
def test_top_discord_equals_exhaustive_search(monkeypatch, seed):
    """Seeds 1 and 99 disagreed before (2 of 100 walks)."""
    x = _walk(seed)
    found, intervals = _candidates(monkeypatch, x, 20, 3, 3, "none", 0.01, 1)
    top, nn, n_best = _exhaustive_top(x, intervals)
    assert n_best == 1
    assert ((found[0].start, found[0].end), found[0].nn_distance) == (top, nn)


def test_ecg0606_three_discords():
    """The README example. Before, the second discord was [311, 418) at 0.0437 and the third
    [23, 126) at 0.0348; the exhaustive search gives the values below."""
    from saxpy import ecg0606_path

    dd = np.genfromtxt(ecg0606_path(), delimiter=",")
    found = find_discords_rra(dd, win_size=100, num_discords=3)
    assert [(d.start, d.end, d.nn_distance) for d in found] == [
        (430, 531, 0.05258209490111305),
        (315, 418, 0.041257250309891184),
        (23, 126, 0.03454033393429082),
    ]


def test_zone_end_in_the_random_phase():
    """In the random phase an interval starting at the candidate's end is a neighbour: a
    zone one point wider (start <= mark_end) reports [142, 163) at 0.24133. The pins are
    saxpy's own; no other implementation was run on this walk."""
    found = find_discords_rra(_walk(53), 20, 3, 3, "none", 0.01, 3)
    assert [(d.start, d.end, d.nn_distance) for d in found] == [
        (37, 58, 0.24386413105465374),
        (142, 163, 0.22966486748134324),
        (13, 34, 0.1935886924071049),
    ]


def test_r_walk_without_its_short_end_stretch():
    """R's set.seed(30) walk (cumsum(rnorm(200)), 17 digits). jmotif-R 1.4.0 and saxpy 2.4.0
    give a third discord of [173, 194) at 0.20214: the nearest neighbour of [175, 196) was
    [196, 200), a zero-coverage stretch at the end, shorter than the window, which is no
    longer an interval (ruling 2026-12-15). It used to pin the zone end, as the test above
    does now."""
    x = np.array(Path(__file__).with_name("r_walk_seed30.txt").read_text().split(), dtype=float)
    found = find_discords_rra(x, 20, 3, 3, "none", 0.01, 3)
    assert [(d.start, d.end, d.nn_distance) for d in found] == [
        (49, 72, 0.30672189101258995),
        (73, 94, 0.26663596698604336),
        (175, 196, 0.21699613425240052),
    ]


@pytest.mark.parametrize("seed", [0, 1, 7, None])
def test_result_does_not_depend_on_random_state(seed):
    x = _walk(99, 300)
    base = find_discords_rra(x, 30, 4, 4, "exact", 0.01, 3, random_state=0)
    assert find_discords_rra(x, 30, 4, 4, "exact", 0.01, 3, random_state=seed) == base
