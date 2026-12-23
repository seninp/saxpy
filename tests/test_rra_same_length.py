"""A grammar-rule interval is an RRA candidate only if an interval of its length starts
outside its exclusion zone (ruling 36).

Without one, its nearest neighbour is a shorter or longer interval resampled to its length,
at a distance the resampling made up. On a periodic series the longest rule interval was
reported. Zero-coverage runs stay candidates; every interval stays a neighbour.
"""

import numpy as np

import saxpy.rra as rra
from saxpy.rra import find_discords_rra


def _intervals(monkeypatch, x, *args):
    seen = {}
    orig = rra._find_best_rra_discord

    def capture(series, win_size, grammar, indexes, intervals, global_visited, *a, **k):
        if not global_visited:
            seen["intervals"] = [(iv.rule_id, iv.start, iv.end, iv.candidate) for iv in intervals]
        return orig(series, win_size, grammar, indexes, intervals, global_visited, *a, **k)

    monkeypatch.setattr(rra, "_find_best_rra_discord", capture)
    return find_discords_rra(x, *args), seen["intervals"]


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
