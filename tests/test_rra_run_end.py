"""RRA's spans under numerosity reduction and its end stretches (ruling 2026-12-15).

Under "exact" and "mindist" a token stands for a run of windows, and a rule occurrence ends
where the last window of its last token's run ends (jmotif-gi 2.2.0
``GIUtils.toTimeSeriesInterval``). A zero-coverage stretch that touches the first or the last
point is a candidate only if it is at least max(min_uncovered, win_size) long, with
min_uncovered = max(2, paa_size); an interior stretch needs min_uncovered.

Under "none" every run is one window, so spans are those of 2.4.0. The "none" results pinned
elsewhere hold that: test_rra_exclusion.py test_ecg0606_three_discords. The end-stretch
rule applies under "none" too: in test_rra_exclusion.py test_r_walk_without_its_short_end_stretch
the third discord changed because its nearest neighbour, a short end stretch, is gone.
"""

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.repair import RepairRule
from saxpy.rra import find_discords_rra


def _record(monkeypatch):
    """The intervals of RRA's first search."""
    seen = {}
    find = rra._find_best_rra_discord

    def record(series, win_size, grammar, indexes, intervals, *args, **kwargs):
        if not seen:
            seen["intervals"] = [(iv.rule_id, iv.start, iv.end) for iv in intervals]
        return find(series, win_size, grammar, indexes, intervals, *args, **kwargs)

    monkeypatch.setattr(rra, "_find_best_rra_discord", record)
    return seen


@pytest.mark.parametrize(
    "occurrences, zero, nr_strategy",
    [
        # [0, 9) and [91, 100) are w - 1 long and dropped; [30, 34), min_uncovered long, is kept
        ([(9, 20), (34, 81)], [(30, 34)], "mindist"),
        # [0, 10) and [90, 100) are w long and kept; [30, 33) is shorter than min_uncovered
        ([(10, 20), (33, 80)], [(0, 10), (90, 100)], "none"),
    ],
)
def test_end_stretches_need_a_window_and_interior_stretches_min_uncovered(
    monkeypatch, occurrences, zero, nr_strategy
):
    """One rule over a 100-point series, window 10, PAA 4 (min_uncovered 4), one token a
    window: occurrence (a, b) covers [a, b + 10). The words and the grammar are given, so
    the stretches no rule covers are known exactly. The rule holds under every strategy."""
    n, w = 100, 10
    words = {"a": list(range(n - w + 1))}
    monkeypatch.setattr(rra, "sax_via_window", lambda *args, **kwargs: words)
    grammar = {
        0: RepairRule(rule_id=0, intervals=[(0, n - w)]),
        1: RepairRule(rule_id=1, intervals=occurrences),
    }
    monkeypatch.setattr(rra, "str_to_repair_grammar", lambda s: grammar)
    seen = _record(monkeypatch)
    x = np.random.default_rng(0).standard_normal(n).cumsum()
    find_discords_rra(x, w, 4, 4, nr_strategy, 0.01, 1)
    assert [(s, e) for r, s, e in seen["intervals"] if r == -1] == zero
    covered = [(s, e) for r, s, e in seen["intervals"] if r == 1]
    assert covered == [(a, b + w) for a, b in occurrences]
