"""RRA's spans under numerosity reduction and its end stretches (ruling 2026-12-15).

Under "exact" and "mindist" a token stands for a run of windows, and a rule occurrence ends
where the last window of its last token's run ends (jmotif-gi 2.2.0
``GIUtils.toTimeSeriesInterval``). A zero-coverage stretch that touches the first or the last
point is a candidate only if it is at least max(min_uncovered, win_size) long, with
min_uncovered = max(2, paa_size); an interior stretch needs min_uncovered.

Under "none" every run is one window, so spans are those of 2.4.0. The "none" results pinned
elsewhere hold that: test_rra_exclusion.py test_walk_one_top_discord and
test_ecg0606_three_discords, and test_rra_same_length.py test_periodic_sine. The end-stretch
rule applies under "none" too: in test_rra_exclusion.py test_r_walk_without_its_short_end_stretch
the third discord changed because its nearest neighbour, a short end stretch, is gone.
"""

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.repair import RepairRule
from saxpy.rra import _run_end, find_discords_rra
from saxpy.sax import sax_via_window


def _record(monkeypatch):
    """The grammar, token positions and intervals of RRA's first search."""
    seen = {}
    find = rra._find_best_rra_discord

    def record(series, win_size, grammar, indexes, intervals, *args, **kwargs):
        if not seen:
            seen["grammar"], seen["indexes"] = grammar, list(indexes)
            seen["intervals"] = [(iv.rule_id, iv.start, iv.end) for iv in intervals]
        return find(series, win_size, grammar, indexes, intervals, *args, **kwargs)

    monkeypatch.setattr(rra, "_find_best_rra_discord", record)
    return seen


def test_a_token_ends_with_the_last_window_of_its_run():
    """Tokens at windows 0, 3, 5, 9 and 12 of a 16-point series, window 4: the runs are
    0-2, 3-4, 5-8, 9-11 and 12 (the last window), so the spans end at 6, 8, 12, 15 and 16.
    2.4.0 ended them at the first window's end: 4, 7, 9, 13, 16."""
    indexes = [0, 3, 5, 9, 12]
    assert [_run_end(indexes, t, 16, 4) for t in range(5)] == [6, 8, 12, 15, 16]


@pytest.mark.parametrize("nr_strategy", ["none", "exact", "mindist"])
@pytest.mark.parametrize(
    "occurrences, zero",
    [
        # [0, 9) and [91, 100) are w - 1 long and dropped; [30, 34), min_uncovered long, is kept
        ([(9, 20), (34, 81)], [(30, 34)]),
        # [0, 10) and [90, 100) are w long and kept; [30, 33) is shorter than min_uncovered
        ([(10, 20), (33, 80)], [(0, 10), (90, 100)]),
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


def test_exact_occurrences_end_where_the_run_of_equal_words_ends(monkeypatch):
    """Under "exact" the run of a token is the stretch of windows, in the "none" words,
    that keep its word; the occurrence ends w points after the last of them."""
    x = np.random.default_rng(4).standard_normal(300).cumsum()
    w = 30
    seen = _record(monkeypatch)
    find_discords_rra(x, w, 4, 4, "exact", 0.01, 1)
    every = sax_via_window(x, w, 4, alphabet_size=4, nr_strategy="none")
    word_at = {p: word for word, positions in every.items() for p in positions}
    word = [word_at[p] for p in range(len(x) - w + 1)]
    indexes = seen["indexes"]

    def last_window(p):
        while p + 1 < len(word) and word[p + 1] == word[p]:
            p += 1
        return p

    rules = [(rid, rule) for rid, rule in seen["grammar"].items() if rid not in (0, -1)]
    occurrences = [(rid, a, b) for rid, rule in rules for a, b in rule.intervals]
    expected = [(rid, indexes[a], last_window(indexes[b]) + w) for rid, a, b in occurrences]
    # the search sees the intervals rarest rule first, so compare them in one order
    assert sorted(iv for iv in seen["intervals"] if iv[0] != -1) == sorted(expected)
    # 2.4.0 ended an occurrence w points after the first window of its last token: 21 of the
    # 32 occurrences end later now
    old = [(rid, indexes[a], indexes[b] + w) for rid, a, b in occurrences]
    assert (sum(e[2] > o[2] for e, o in zip(expected, old, strict=True)), len(old)) == (21, 32)
