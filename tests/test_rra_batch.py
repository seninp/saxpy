"""RRA's random-order scan in NumPy blocks, against the code of saxpy 2.3.0.

``_find_best_rra_discord`` now builds the list of random-order neighbours with array
operations, shuffles it with ``_shuffle`` (the draws of ``random.Random.shuffle``), computes
the distances in blocks (``_block_distances``) and replays the one-call-per-neighbour loop over
each block. The 2.3.0 per-discord search is copied below as the reference;
``find_discords_rra`` with either search must give the same discords (bits and
Python types), the same distance counts, leave the ``random.Random`` in the same state, and
raise, warn and log the same.
"""

import hashlib
import importlib.util
import itertools
import logging
import math
import os
import pathlib
import random
import struct
import sys
import types
import warnings

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.rra import RRADiscord, _normalized_distance, _span_znorm, find_discords_rra

NEW = rra._find_best_rra_discord


def reference(
    series,
    win_size,
    grammar,
    indexes,
    intervals,
    global_visited,
    rng,
    znorm_threshold=0.01,
    cache=None,
    stops=None,  # added
):
    """``_find_best_rra_discord`` of saxpy 2.3.0 (db012dc), with its comments removed.

    The lines marked ``# added`` count the distances (returned with the discord, as the
    search now does) and, if ``stops`` is a list, append ``(distances examined, abandoned)``
    for every random-order scan. The lines marked ``# changed`` end an occurrence where the
    last window of its last token's run ends (ruling 2026-12-15), worked out apart from
    ``saxpy.rra._run_end``: the token of window p is the last token that starts at or before
    p. The lines marked ``# tie`` rank an uncovered stretch (rule -1) above a rule interval at an
    equal nn distance (ruling 2026-12-21). The reference calls today's ``_span_znorm`` and
    ``_normalized_distance``, which the block change leaves alone; it shares them with saxpy, so
    the bits of the z-norm path rest on the golden values in ``test_rra_exclusion.py``,
    ``test_fast_paths.py`` and ``test_span_znorm_has_the_bits_of_2_3_0`` below. Edit it only on
    a ruling, never to follow saxpy.
    """
    best_position = -1
    best_length = -1
    best_rule = 0
    best_distance = -1.0
    calls = 0  # added

    n_intervals = len(intervals)
    windows = np.arange(len(series) - win_size + 1)  # changed
    token_of = np.searchsorted(indexes, windows, side="right") - 1  # changed

    for c in intervals:
        if not c.candidate or c.start in global_visited:
            continue
        mark_start = max(0, c.start - (c.end - c.start))
        mark_end = min(len(series), c.end)
        compared = set()

        nn_distance = np.inf
        do_random_search = True

        c_len = c.end - c.start
        c_znorm = _span_znorm(series, c.start, c.end, c_len, znorm_threshold, cache)

        for occ_start, occ_end in grammar[c.rule_id].intervals:
            if c.rule_id == -1:
                start, end = occ_start, occ_end
            else:
                start = indexes[occ_start]
                last_window = int(np.searchsorted(token_of, occ_end, side="right")) - 1  # changed
                end = last_window + win_size  # changed
            if mark_start <= start < mark_end or (start, end) in compared:
                continue
            compared.add((start, end))
            dist = _normalized_distance(
                c.start, c.end, start, end, series, znorm_threshold, ref_znorm=c_znorm, cache=cache
            )
            calls += 1  # added
            if dist < nn_distance:
                nn_distance = dist
            if dist < best_distance:
                do_random_search = False
                break

        if do_random_search:
            candidates = [
                j
                for j in range(n_intervals)
                if not mark_start <= intervals[j].start < mark_end
                and (intervals[j].start, intervals[j].end) not in compared
            ]
            rng.shuffle(candidates)
            examined, abandoned = 0, False  # added
            for j in candidates:
                ri = intervals[j]
                dist = _normalized_distance(
                    c.start,
                    c.end,
                    ri.start,
                    ri.end,
                    series,
                    znorm_threshold,
                    ref_znorm=c_znorm,
                    cache=cache,
                )
                calls += 1  # added
                examined += 1  # added
                if dist < best_distance:
                    nn_distance = dist
                    abandoned = True  # added
                    break
                if dist < nn_distance:
                    nn_distance = dist
            if stops is not None and candidates:  # added
                stops.append((examined, abandoned))  # added

        key = (nn_distance, c.rule_id == -1)  # tie
        if np.isfinite(nn_distance) and key > (best_distance, best_rule == -1):  # tie
            best_distance = nn_distance
            best_position = c.start
            best_length = c.end - c.start
            best_rule = c.rule_id

    discord = RRADiscord(  # added: 2.3.0 returns RRADiscord(...) itself
        rule_id=best_rule,
        start=best_position,
        end=best_position + best_length,
        length=best_length,
        nn_distance=best_distance,
    )
    return discord, calls  # added: the count


def bits(found):
    """Each discord's fields, the Python type of each, and ``nn_distance`` as its 8 bytes."""
    return [
        (
            type(d).__name__,
            *(type(v).__name__ for v in (d.rule_id, d.start, d.end, d.length, d.nn_distance)),
            d.rule_id,
            d.start,
            d.end,
            d.length,
            struct.pack(">d", d.nn_distance).hex(),
        )
        for d in found
    ]


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append((record.levelname, record.getMessage()))


def outcome(search, monkeypatch, series, *args, rng=lambda: 0, **kwargs):
    """Everything observable of one ``find_discords_rra`` call with ``search`` as its
    per-discord search; ``rng`` makes a fresh ``random_state``."""
    counts = []

    def counted(*a, **k):
        found, n = search(*a, **k)
        counts.append(n)
        return found, n

    monkeypatch.setattr(rra, "_find_best_rra_discord", counted)
    random_state = rng()
    records, log = _Records(), logging.getLogger("saxpy.discord")
    log.addHandler(records)
    level, log.level = log.level, logging.DEBUG
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = bits(find_discords_rra(series, *args, random_state=random_state, **kwargs))
            except Exception as e:  # the error is part of the result
                result = (type(e).__name__, str(e))
    finally:
        log.removeHandler(records)
        log.level = level
    state = random_state.getstate() if isinstance(random_state, random.Random) else None
    return (
        result,
        counts,
        state,
        [(w.category.__name__, str(w.message)) for w in caught],
        records.lines,
    )


def assert_same(monkeypatch, series, *args, **kwargs):
    new = outcome(NEW, monkeypatch, series, *args, **kwargs)
    assert new == outcome(reference, monkeypatch, series, *args, **kwargs)
    return new


def _walk(seed, n=300):
    return np.random.default_rng(seed).standard_normal(n).cumsum()


# (first block, largest block, values per block): the default, one distance per block, and
# small odd blocks, so that scans stop at the first, a middle and the last distance of a block
BLOCKS = [(16, 512, 1 << 20), (1, 1, 1 << 20), (2, 2, 1 << 20), (3, 7, 1 << 20), (5, 9, 300)]
PARAMS = [
    (30, 4, 4, "none", 3),
    (10, 5, 6, "none", 2),
    (30, 4, 4, "exact", 3),
    (20, 3, 5, "mindist", 2),
    (8, 3, 3, "none", 4),
]


@pytest.mark.parametrize("blocks", BLOCKS)
def test_random_walks_equal_the_2_3_0_search(monkeypatch, blocks):
    for name, value in zip(("_FIRST_BLOCK", "_MAX_BLOCK", "_BLOCK_VALUES"), blocks, strict=True):
        monkeypatch.setattr(rra, name, value)
    n_found = 0
    for seed in range(6):
        for win, paa, alpha, nr, k in PARAMS:
            result, *_ = assert_same(monkeypatch, _walk(7000 + seed), win, paa, alpha, nr, 0.01, k)
            n_found += len(result)
    assert n_found > 50


@pytest.mark.parametrize("blocks", [(1, 1), (2, 2), (3, 3), (4, 8)])
def test_scans_stop_at_the_first_and_last_distance_of_a_block(monkeypatch, blocks):
    """With blocks of b distances, the reference's random-order scans stop (abandon) at
    every offset within a block, the first and the last included, and the blocked search
    gives the reference's results there."""
    first, largest = blocks
    monkeypatch.setattr(rra, "_FIRST_BLOCK", first)
    monkeypatch.setattr(rra, "_MAX_BLOCK", largest)
    where, full_scans = set(), 0  # (first of its block, last of its block) for each stop
    for seed in range(6):
        for win, paa, alpha, nr, k in PARAMS[:2]:
            stops = []

            def recorded(*a, stops=stops, **kw):
                return reference(*a, **kw, stops=stops)

            series = _walk(7100 + seed)
            new = outcome(NEW, monkeypatch, series, win, paa, alpha, nr, 0.01, k)
            assert new == outcome(recorded, monkeypatch, series, win, paa, alpha, nr, 0.01, k)
            for examined, abandoned in stops:
                full_scans += not abandoned
                if abandoned:
                    start, size = 0, first  # find the block holding distance `examined`
                    while start + size < examined:
                        start, size = start + size, min(2 * size, largest)
                    where.add((examined == start + 1, examined == start + size))
    if largest == 1:
        assert where == {(True, True)}
    else:
        assert {(True, False), (False, True)} <= where
        assert (False, False) in where or largest == 2  # and a middle one
    assert full_scans > 0  # some scans ran out of neighbours without abandoning


SINE = np.sin(2 * np.pi * np.arange(600) / 50)
EDGE_SERIES = {
    "flat": np.full(200, 3.0),
    "flat stretches": np.concatenate([_walk(1, 100), np.zeros(80), _walk(2, 120)]),
    "nan values": np.where(np.arange(300) % 37 == 0, np.nan, _walk(3)),
    "tiled, exact repeats": np.tile(_walk(4, 50), 6),
    "sine": SINE,
    "sine with a bump": SINE + np.where((np.arange(600) > 300) & (np.arange(600) < 320), 0.5, 0),
    "short, no neighbour": _walk(5, 35),
    "no rules, one zero-coverage run": _walk(5007),
    "zero-coverage run at the end": _walk(5006),
    "huge values": _walk(6) * 1e300,
    "tiny values": _walk(7) * 1e-300,
    "ints": np.round(_walk(8) * 3).astype(int),
    "list": _walk(9).tolist(),
}


@pytest.mark.parametrize("name", list(EDGE_SERIES))
@pytest.mark.parametrize("args", [(20, 4, 4, "none", 3), (10, 5, 6, "exact", 2), (30, 3, 3)])
def test_edge_series_equal_the_2_3_0_search(monkeypatch, name, args):
    monkeypatch.setattr(rra, "_FIRST_BLOCK", 3)
    monkeypatch.setattr(rra, "_MAX_BLOCK", 5)
    assert_same(monkeypatch, EDGE_SERIES[name], *args)


class _Subclass(random.Random):
    """A subclass: ``_shuffle`` must leave the drawing to its ``shuffle``."""


ARGUMENTS = [
    {"rng": lambda: 3},
    {"rng": lambda: np.int64(11)},
    {"rng": lambda: np.random.default_rng(5)},
    {"rng": lambda: random.Random(8)},
    {"rng": lambda: _Subclass(8)},
    {"znorm_threshold": 1},
    {"znorm_threshold": np.float32(0.25)},
    {"znorm_threshold": np.float64(0.5)},
    {"znorm_threshold": 3.0},
    {"span_cache_mb": 0},
    {"span_cache_mb": None},
    {"span_cache_mb": 0.002},  # fills after a few spans
    {"num_discords": np.int8(5)},
    {"win_size": np.int64(25)},
    # rejected arguments: the same error
    {"znorm_threshold": 0.0},
    {"rng": lambda: -1},
    {"rng": lambda: True},
    {"num_discords": 0},
    {"win_size": 400},
    {"span_cache_mb": -1},
    {"paa_size": 40},
]


@pytest.mark.parametrize("kwargs", ARGUMENTS, ids=lambda kw: repr(kw)[:40])
def test_argument_types_equal_the_2_3_0_search(monkeypatch, kwargs):
    kwargs = {"win_size": 25, "paa_size": 4, "alphabet_size": 4, "num_discords": 3, **kwargs}
    for seed in (7200, 7201, 5006):
        assert_same(monkeypatch, _walk(seed), **kwargs)


def test_a_random_subclass_draws_through_its_own_shuffle():
    seen = []

    class Logged(random.Random):
        def shuffle(self, x):
            seen.append(len(x))
            super().shuffle(x)

    x, y = list(range(50)), list(range(50))
    rra._shuffle(x, Logged(1))
    random.Random(1).shuffle(y)
    assert seen == [50] and x == y


def test_an_unchecked_python_shuffles_with_random_shuffle(monkeypatch):
    seen = []
    shuffle = random.Random.shuffle

    def spy(self, x):
        seen.append(len(x))
        shuffle(self, x)

    monkeypatch.setattr(random.Random, "shuffle", spy)
    monkeypatch.setattr(rra, "_SHUFFLE_CHECKED", ())
    x, y = list(range(30)), list(range(30))
    rra._shuffle(x, random.Random(2))
    shuffle(random.Random(2), y)
    assert seen == [30] and x == y


@pytest.mark.parametrize("seed", range(12))
def test_shuffle_draws_as_random_shuffle(monkeypatch, seed):
    """The copied loop against random.Random.shuffle on the Python running the test, listed in
    _SHUFFLE_CHECKED or not: a pass is the evidence for listing a new Python, a failure means
    leave it out or change _shuffle."""
    shuffle = random.Random.shuffle

    def unexpected(self, x):
        raise AssertionError("_shuffle fell back to random.Random.shuffle")

    monkeypatch.setattr(rra, "_SHUFFLE_CHECKED", (sys.version_info[:2],))
    monkeypatch.setattr(random.Random, "shuffle", unexpected)
    for n in [*range(70), 127, 128, 129, 255, 256, 257, 1000, 4097]:
        ours, theirs = random.Random(seed), random.Random(seed)
        a, b = list(range(n)), list(range(n))
        rra._shuffle(a, ours)
        shuffle(theirs, b)
        assert a == b, n
        assert ours.getstate() == theirs.getstate(), n


def _with_own(name, seed=4):
    """A random.Random with its own ``name`` set on the instance, and the calls it gets."""
    rng, calls = random.Random(seed), []
    if name == "getrandbits":  # delegates, and counts
        draw = rng.getrandbits
        rng.getrandbits = lambda k: calls.append(k) or draw(k)
    elif name == "_randbelow":  # does not delegate
        rng._randbelow = lambda n: calls.append(n) or n // 2
    else:  # shuffle, without drawing
        rng.shuffle = lambda x: calls.append(len(x)) or x.reverse()
    return rng, calls


@pytest.mark.parametrize("name", ["getrandbits", "_randbelow", "shuffle"])
def test_an_instance_with_its_own_draws_shuffles_as_in_2_3_0(monkeypatch, name):
    """2.3.0 calls ``rng.shuffle``, so it reaches what an instance sets on itself."""
    seen = {}
    for label, search in (("new", NEW), ("2.3.0", reference)):
        rng, calls = _with_own(name)
        seen[label] = outcome(search, monkeypatch, _walk(7400), 25, 4, 4, rng=lambda r=rng: r)
        seen[label] += (calls,)
    assert seen["new"] == seen["2.3.0"]
    assert seen["new"][-1]  # the instance's own method was called


@pytest.mark.parametrize("use_cache", [False, True])
def test_block_distances_have_the_bits_of_normalized_distance(use_cache):
    """Reference shorter, longer, equal and mixed in one block, every block size."""
    series = _walk(11, 2000)
    rng = np.random.default_rng(12)
    cache = rra._SpanCache(math.inf) if use_cache else None
    for _ in range(60):
        c_start, c_len = int(rng.integers(0, 1700)), int(rng.integers(2, 250))
        c_znorm = _span_znorm(series, c_start, c_start + c_len, c_len, 0.01, cache)
        k = int(rng.integers(1, 40))
        lens = rng.integers(2, 250, size=k)
        if rng.random() < 0.3:
            lens[:] = lens[0]  # one compared length
        spans = [
            (int(s), int(s + n)) for s, n in zip(rng.integers(0, 1700, size=k), lens, strict=True)
        ]
        got, _ = rra._block_distances(series, c_start, c_start + c_len, c_znorm, spans, 0.01, cache)
        want = [
            _normalized_distance(c_start, c_start + c_len, s, e, series, 0.01, c_znorm, cache)
            for s, e in spans
        ]
        assert [type(v) for v in got] == [float] * k
        assert [struct.pack(">d", v) for v in got] == [struct.pack(">d", v) for v in want]


def test_a_block_holds_at_most_block_values_points(monkeypatch):
    """A block of more than one pair holds at most _BLOCK_VALUES points, and the cap does
    set some block sizes."""
    monkeypatch.setattr(rra, "_BLOCK_VALUES", 300)
    block, seen = rra._block_distances, []

    def checked(series, c_start, c_end, c_znorm, spans, *args):
        seen.append((len(spans), c_end - c_start))
        assert len(spans) == 1 or len(spans) * (c_end - c_start) <= 300
        return block(series, c_start, c_end, c_znorm, spans, *args)

    monkeypatch.setattr(rra, "_block_distances", checked)
    find_discords_rra(_walk(7300), 30, 4, 4, num_discords=3)
    assert any(1 < rows == 300 // c_len for rows, c_len in seen)  # the cap set a block's size


def _spiked():
    """A 2,000-point random walk times 1e-3 with two [1e154, -1e154] spikes: windows that hold
    a spike z-normalize the rest to about 1e-157, so some squared differences underflow."""
    g = np.random.default_rng(3)
    x = g.standard_normal(2000).cumsum() * 1e-3
    for p in g.integers(0, 1998, 2):
        x[p : p + 2] = [1e154, -1e154]
    return x


# (series, win_size, znorm_threshold): with spikes squared differences underflow in
# distance.py; in the other two z-normalization underflows as well: the tiny walk's spans all
# become zeros, the z-norm underflow series keeps its discords.
FP_SERIES = {
    "spikes": lambda: (_spiked(), 8, 1e-6),
    "tiny walk": lambda: (_walk(7) * 1e-300, 20, 1e-305),
    "z-norm underflow": lambda: (*_znorm_underflow_series(), 1e-200),
}


def _under_errstate(search, monkeypatch, errstate, name="spikes"):
    monkeypatch.setattr(rra, "_find_best_rra_discord", search)
    x, win, threshold = FP_SERIES[name]()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with np.errstate(**errstate):
                found = find_discords_rra(
                    x, win, 4, 4, num_discords=3, random_state=3, znorm_threshold=threshold
                )
            result = bits(found)
        except FloatingPointError as e:
            result = (type(e).__name__, str(e))
    return result, [
        (w.category.__name__, str(w.message), os.path.basename(w.filename), w.lineno)
        for w in caught
    ]


@pytest.mark.parametrize(
    "errstate", [{}, {"under": "warn"}, {"under": "raise"}, {"all": "raise"}, {"all": "warn"}]
)
@pytest.mark.parametrize("blocks", [(16, 512), (512, 512)])
@pytest.mark.parametrize("name", list(FP_SERIES))
def test_floating_point_conditions_are_those_of_2_3_0(monkeypatch, errstate, blocks, name):
    """A block that meets a floating-point condition is redone one pair at a time by
    `_normalized_distance`, as in 2.3.0, so a caller's np.seterr sees 2.3.0's warnings, one
    per condition in a distance or span 2.3.0 computes, or its FloatingPointError. That the
    redone pairs are computed only as they are read is checked by
    test_a_redone_block_computes_only_the_distances_read."""
    monkeypatch.setattr(rra, "_FIRST_BLOCK", blocks[0])
    monkeypatch.setattr(rra, "_MAX_BLOCK", blocks[1])
    new = _under_errstate(NEW, monkeypatch, errstate, name)
    assert new == _under_errstate(reference, monkeypatch, errstate, name)
    if errstate.get("under") == "warn" or errstate.get("all") == "warn":
        files = {w[2] for w in new[1]}
        assert len(new[1]) > 1
        assert (
            files == {"distance.py"} if name == "spikes" else files <= {"distance.py", "znorm.py"}
        )
    elif "raise" in errstate.values():
        assert new[0][0] == "FloatingPointError"
    else:
        assert new[1] == [] and (len(new[0]) == 3 or name == "tiny walk")


def test_a_redone_block_computes_only_the_distances_read(monkeypatch):
    """After a floating-point condition the block's pairs are computed as they are read, so a
    scan that stops inside it computes, and warns for, only the pairs 2.3.0 computes."""
    monkeypatch.setattr(rra, "_FIRST_BLOCK", 16)

    def condition(*args):
        raise FloatingPointError("underflow encountered in multiply")

    calls, normalized = [], rra._normalized_distance

    def counted(*args, **kwargs):
        calls.append(args[:4])
        return normalized(*args, **kwargs)

    monkeypatch.setattr(rra, "_block_distances", condition)
    monkeypatch.setattr(rra, "_normalized_distance", counted)
    series = _walk(7500)
    spans = [(s, s + 20) for s in range(100, 260, 4)]
    c_znorm = _span_znorm(series, 0, 30, 30, 0.01, None)
    dists = rra._distances_in_blocks(series, 0, 30, c_znorm, spans, range(40), 0.01, None)
    first = [next(dists) for _ in range(20)]  # the first block of 16 and 4 of the next
    assert calls == [(0, 30, s, e) for s, e in spans[:20]]
    assert first == [normalized(0, 30, s, e, series, 0.01) for s, e in spans[:20]]


def test_span_znorm_has_the_bits_of_2_3_0():
    """Golden values: sha256 of ``_span_znorm(...).tobytes()`` under saxpy 2.3.0 (NumPy 2.5.5
    and 1.22.4 alike), at full length and PAA-reduced."""
    series = np.random.default_rng(11).standard_normal(2000).cumsum()
    golden = {
        (0, 100, 100): "9fdd86726a6b846a",
        (50, 173, 100): "11427f62cc729cd2",
        (300, 340, 7): "e079d716b3fec0ac",
        (5, 1005, 37): "6202b9ce972ac0f7",
        (1900, 1903, 2): "970cc5f7d1c0cb8c",
    }
    for (s, e, m), digest in golden.items():
        z = _span_znorm(series, s, e, m, 0.01, None)
        assert hashlib.sha256(z.tobytes()).hexdigest()[:16] == digest, (s, e, m)


def _znorm_underflow_series():
    """A random walk of 300 or 600 points with a stretch scaled by 1e-160, whose spans
    underflow in z-normalization. The draws are kept in the order of the script that found
    it."""
    g = np.random.default_rng(0)
    n = int(g.choice([300, 600]))
    x = g.standard_normal(n).cumsum()
    a, length = int(g.integers(0, n // 2)), int(g.integers(n // 8, n // 3))
    x[a : a + length] = g.standard_normal(length).cumsum() * 1e-160
    return x, int(g.choice([8, 12, 20]))


def _cache_history(search, monkeypatch, x, win, budget, threshold):
    """The span cache's keys, in insertion order, after each per-discord search, and the
    warnings under ``np.errstate(under="warn")``."""
    snapshots = []

    def recorded(*args, **kwargs):
        found = search(*args, **kwargs)
        cache = kwargs.get("cache")
        snapshots.append(None if cache is None else (list(cache.spans), cache.used))
        return found

    monkeypatch.setattr(rra, "_find_best_rra_discord", recorded)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(under="warn"):
            found = find_discords_rra(
                x,
                win,
                4,
                4,
                num_discords=3,
                random_state=0,
                znorm_threshold=threshold,
                span_cache_mb=budget,
            )
    warned = [(str(w.message), os.path.basename(w.filename), w.lineno) for w in caught]
    return bits(found), snapshots, warned


CACHE_SERIES = {
    "z-norm underflow": (*_znorm_underflow_series(), 1e-200),
    "walk 7600": (_walk(7600), 20, 0.01),
    "walk 7601": (_walk(7601, 500), 12, 0.01),
}


# 0.1074 MiB (0.004 * 1.6**7, a budget of the hunt that found the extra warnings) fills during
# the first search on the z-norm underflow series and the second on walk 7601; walk 7600
# never fills it. 0.002 and 0.02 fill during the first search on all three.
@pytest.mark.parametrize("budget", [0.002, 0.02, 0.1074, None])
@pytest.mark.parametrize("name", list(CACHE_SERIES))
def test_the_span_cache_holds_the_spans_of_2_3_0_in_its_order(monkeypatch, budget, name):
    """A block's spans enter the cache only as their distances are read, so a bounded cache
    fills with 2.3.0's spans, and a span that warns when computed warns as often."""
    x, win, threshold = CACHE_SERIES[name]
    new = _cache_history(NEW, monkeypatch, x, win, budget, threshold)
    assert new == _cache_history(reference, monkeypatch, x, win, budget, threshold)
    assert all(snapshot[0] for snapshot in new[1])
    if name == "z-norm underflow":
        assert any(f == "znorm.py" and "underflow" in msg for msg, f, _ in new[2])


def _sizes(monkeypatch, n_spans, read=None, c_len=30, values=None):
    """Block sizes _distances_in_blocks asks _block_distances for, reading ``read`` distances."""
    if values is not None:
        monkeypatch.setattr(rra, "_BLOCK_VALUES", values)
    sizes, block = [], rra._block_distances

    def spy(series, c_start, c_end, c_znorm, spans, *args):
        sizes.append(len(spans))
        return block(series, c_start, c_end, c_znorm, spans, *args)

    monkeypatch.setattr(rra, "_block_distances", spy)
    series = _walk(1, 400)
    spans = [(s % 350, s % 350 + 20) for s in range(n_spans)]
    c_znorm = _span_znorm(series, 0, c_len, c_len, 0.01, None)
    gen = rra._distances_in_blocks(series, 0, c_len, c_znorm, spans, range(n_spans), 0.01, None)
    got = list(itertools.islice(gen, read if read is not None else n_spans))
    assert len(got) == (read if read is not None else n_spans)
    return sizes


def test_block_schedule_doubles_from_first_to_max(monkeypatch):
    assert _sizes(monkeypatch, 2100) == [16, 32, 64, 128, 256, 512, 512, 512, 68]


def test_block_rows_are_capped_by_block_values(monkeypatch):
    # 3000 values / 30 points = 100 rows at most
    assert _sizes(monkeypatch, 400, values=3000) == [16, 32, 64, 100, 100, 88]


def test_a_reference_longer_than_block_values_gets_one_row_blocks(monkeypatch):
    assert _sizes(monkeypatch, 5, values=20) == [1, 1, 1, 1, 1]


def test_reading_into_a_block_computes_no_further_block(monkeypatch):
    assert _sizes(monkeypatch, 2100, read=17) == [16, 32]
    # stopping on the last distance of a block computes no next block
    monkeypatch.undo()
    assert _sizes(monkeypatch, 2100, read=16) == [16]


def _bench():
    root = pathlib.Path(rra.__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "discord_bench", root / "benchmarks" / "discord_bench.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_reports_the_2_3_0_distance_count(monkeypatch):
    bench = _bench()
    series = _walk(7000, 600)
    args = types.SimpleNamespace(win=30, paa=4, alpha=4, discords=3, seed=0)
    counts = []

    def ref(*a, **k):
        found, n = reference(*a, **k)
        counts.append(n)
        return found, n

    probe = bench.Probe()
    got = bench.run_search("rra", series, args, probe, count=True)
    with monkeypatch.context() as m:
        m.setattr(rra, "_find_best_rra_discord", ref)
        want = [
            d.start for d in find_discords_rra(series, 30, 4, 4, num_discords=3, random_state=0)
        ]
    assert got == want
    assert probe.calls == sum(counts) > 0
    # the timing run still works without counting
    assert bench.run_search("rra", series, args, bench.Probe(), count=False) == want


INF_SERIES = np.where(np.arange(300) % 41 == 5, np.inf, _walk(13))
INF_SERIES[np.arange(300) % 53 == 7] = -np.inf


@pytest.mark.parametrize("args", [(20, 4, 4, "none", 3), (10, 5, 6, "exact", 2), (30, 3, 3)])
def test_inf_values_equal_the_2_3_0_search(monkeypatch, args):
    assert_same(monkeypatch, INF_SERIES, *args)


@pytest.mark.parametrize("budget", [0.002, 0.01, 0])
def test_underflow_warnings_with_a_full_span_cache(monkeypatch, budget):
    """``np.errstate(under="warn")`` and a span cache that fills (0: no cache): 2.3.0's
    warnings."""
    with np.errstate(under="warn"):
        assert_same(monkeypatch, _walk(7) * 1e-300, 20, 4, 4, num_discords=3, span_cache_mb=budget)
