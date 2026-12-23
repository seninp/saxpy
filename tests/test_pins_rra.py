"""RRA's results, pinned, as saxpy 147117a gives them on NumPy 1.22.0 and 2.5.5.

For six settings on three walks: the discords (start, end, nn_distance in hex) and the number
of distances each per-discord search computed, also under other block sizes. A change of the
visiting order, of a tie rule, of an abandon test or of an exclusion zone changes a count
before it changes a discord. benchmarks/discord_bench.py must report the count the search
returns. Under a caller's np.seterr the search gives the discords or the error, and the
number of warnings, of FP_OUTCOMES. Run this file as a script to print the pins after a
deliberate change.
"""

import importlib.util
import pathlib
import struct
import types
import warnings

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.rra import find_discords_rra

PINS = {
    (7000, (30, 4, 4, "none", 3)): (
        [
            (26, 57, "0x1.366cb2e129735p-3"),
            (100, 131, "0x1.366cb2e129735p-3"),
            (155, 186, "0x1.31d05162307f5p-3"),
        ],
        [809, 487, 510],
    ),
    (7001, (10, 5, 6, "none", 2)): (
        [(45, 80, "0x1.e47b4fe3a3e44p-3"), (0, 15, "0x1.d77a4c7beedb3p-3")],
        [72, 80],
    ),
    (7001, (30, 4, 4, "exact", 3)): (
        [
            (78, 111, "0x1.5a8b3c71552efp-3"),
            (36, 78, "0x1.4c4554630ae34p-3"),
            (116, 150, "0x1.07c481e204002p-3"),
        ],
        [90, 55, 71],
    ),
    (7002, (20, 3, 5, "mindist", 2)): (
        [(31, 54, "0x1.97f70712e3aa1p-3"), (260, 284, "0x1.92a8470efc2e0p-3")],
        [72, 61],
    ),
    (7002, (10, 5, 6, "exact", 2)): (
        [(88, 110, "0x1.d1ebce6df9438p-3"), (249, 265, "0x1.d1ebce6df9438p-3")],
        [214, 230],
    ),
    (7002, (30, 4, 4, "none", 3)): (
        [
            (186, 217, "0x1.4e9299f4c72b9p-3"),
            (147, 178, "0x1.4bebdf3e2adafp-3"),
            (249, 280, "0x1.2c3815baa3fcbp-3"),
        ],
        [1035, 673, 700],
    ),
}
# (first block, largest block): the default, one distance a block, small odd blocks
BLOCKS = [(16, 512), (1, 1), (3, 7)]


def counted_search(*args, **kwargs):
    """find_discords_rra, and the number of distances each per-discord search computed."""
    counts, find = [], rra._find_best_rra_discord

    def counted(*a, **k):
        found, n = find(*a, **k)
        counts.append(n)
        return found, n

    rra._find_best_rra_discord = counted
    try:
        return find_discords_rra(*args, **kwargs), counts
    finally:
        rra._find_best_rra_discord = find


def pinned(seed, args):
    win, paa, alphabet, nr, k = args
    series = np.random.default_rng(seed).standard_normal(300).cumsum()
    found, counts = counted_search(series, win, paa, alphabet, nr, 0.01, k)
    return [(d.start, d.end, d.nn_distance.hex()) for d in found], counts


@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("seed, args", list(PINS))
def test_discords_and_distance_counts(monkeypatch, seed, args, blocks):
    monkeypatch.setattr(rra, "_FIRST_BLOCK", blocks[0])
    monkeypatch.setattr(rra, "_MAX_BLOCK", blocks[1])
    assert pinned(seed, args) == PINS[(seed, args)]


BENCH_SERIES = np.random.default_rng(7000).standard_normal(600).cumsum()
BENCH_COUNTS = [1576, 1696, 1358]


def _bench():
    root = pathlib.Path(rra.__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "discord_bench", root / "benchmarks" / "discord_bench.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_reports_the_distance_count_of_the_search():
    bench = _bench()
    args = types.SimpleNamespace(win=30, paa=4, alpha=4, discords=3, seed=0)
    probe = bench.Probe()
    got = bench.run_search("rra", BENCH_SERIES, args, probe, count=True)
    found, counts = counted_search(BENCH_SERIES, 30, 4, 4, num_discords=3, random_state=0)
    want = [d.start for d in found]
    assert (got, probe.calls, counts) == (want, sum(counts), BENCH_COUNTS)
    # the timing run still works without counting
    assert bench.run_search("rra", BENCH_SERIES, args, bench.Probe(), count=False) == want


def _spiked():
    """A walk times 1e-3 with two [1e154, -1e154] spikes: squared differences underflow."""
    g = np.random.default_rng(3)
    x = g.standard_normal(2000).cumsum() * 1e-3
    for p in g.integers(0, 1998, 2):
        x[p : p + 2] = [1e154, -1e154]
    return x


def _znorm_underflow_series():
    """A walk with a stretch scaled by 1e-160, whose spans underflow in z-normalization."""
    g = np.random.default_rng(0)
    n = int(g.choice([300, 600]))
    x = g.standard_normal(n).cumsum()
    a, length = int(g.integers(0, n // 2)), int(g.integers(n // 8, n // 3))
    x[a : a + length] = g.standard_normal(length).cumsum() * 1e-160
    return x, int(g.choice([8, 12, 20]))


FP_SERIES = {
    "spikes": lambda: (_spiked(), 8, 1e-6),
    "tiny walk": lambda: (
        np.random.default_rng(7).standard_normal(300).cumsum() * 1e-300,
        20,
        1e-305,
    ),
    "z-norm underflow": lambda: (*_znorm_underflow_series(), 1e-200),
}
ERRSTATES = {"default": {}, "under warn": {"under": "warn"}, "all raise": {"all": "raise"}}
FP_OUTCOMES = {
    ("spikes", "default"): (
        [
            (782, 789, "3fd2751fe57196da"),
            (1359, 1368, "3fd15c98b1d72032"),
            (100, 109, "3fd0721da91acb26"),
        ],
        0,
    ),
    ("spikes", "under warn"): (
        [
            (782, 789, "3fd2751fe57196da"),
            (1359, 1368, "3fd15c98b1d72032"),
            (100, 109, "3fd0721da91acb26"),
        ],
        42,
    ),
    ("spikes", "all raise"): ("FloatingPointError: underflow", 0),
    ("tiny walk", "default"): ([], 0),
    ("tiny walk", "under warn"): ([], 530),
    ("tiny walk", "all raise"): ("FloatingPointError: underflow", 0),
    # The third discord ties the rule interval [485, 494) to the last bit; by the tie rule the
    # uncovered stretch [401, 406) comes first.
    ("z-norm underflow", "default"): (
        [
            (572, 581, "3fd69ce417cb5d28"),
            (250, 256, "3fd4eff2025f53dd"),
            (401, 406, "3fd1a19cc549b00e"),
        ],
        0,
    ),
    ("z-norm underflow", "under warn"): (
        [
            (572, 581, "3fd69ce417cb5d28"),
            (250, 256, "3fd4eff2025f53dd"),
            (401, 406, "3fd1a19cc549b00e"),
        ],
        148,
    ),
    ("z-norm underflow", "all raise"): ("FloatingPointError: underflow", 0),
}


def fp_outcome(name, errstate):
    """The discords (start, end, distance as hex) or the error's name, and the number of
    warnings."""
    x, win, threshold = FP_SERIES[name]()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with np.errstate(**ERRSTATES[errstate]):
                found = find_discords_rra(
                    x, win, 4, 4, num_discords=3, random_state=3, znorm_threshold=threshold
                )
            result = [(d.start, d.end, struct.pack(">d", d.nn_distance).hex()) for d in found]
        except FloatingPointError as e:
            result = "FloatingPointError: " + ("underflow" if "underflow" in str(e) else str(e))
    return result, len(caught)


@pytest.mark.parametrize("errstate", list(ERRSTATES))
@pytest.mark.parametrize("name", list(FP_SERIES))
def test_rra_under_a_callers_seterr(name, errstate):
    """A caller's np.seterr sees the conditions of the distances the search computes."""
    assert fp_outcome(name, errstate) == FP_OUTCOMES[name, errstate]


if __name__ == "__main__":
    print("PINS =", repr({key: pinned(*key) for key in PINS}))
    _, counts = counted_search(BENCH_SERIES, 30, 4, 4, num_discords=3, random_state=0)
    print("BENCH_COUNTS =", repr(counts))
    print("FP_OUTCOMES =", repr({(n, e): fp_outcome(n, e) for n in FP_SERIES for e in ERRSTATES}))
