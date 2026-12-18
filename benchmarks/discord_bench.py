"""Benchmark the saxpy algorithms: distance calls, split wall-clock, peak memory.

For each dataset this measures:

* **distance calls** -- how many subsequence-to-subsequence distances the search
  computes. This is the algorithmic work, and it does not depend on the CPU or
  on how the Python is written. It is counted in a separate instrumented run so
  the counter's own overhead never enters the timings.
* **wall-clock, split in two** -- *prep* (z-normalizing every window and building
  the SAX index or RePair grammar) and *search* (the discord search itself, i.e.
  the time spent inside the per-discord ``find_best_*`` call). Best of
  ``--repeats`` runs, chosen by total time.
* **search cost per distance call** -- search time divided by distance calls.
  This exposes the per-call overhead of the implementation: a vectorized NumPy
  distance is far cheaper than a Python-level call, so wall-clock alone says
  little about how much work an algorithm does.
* **peak memory** above baseline, via ``tracemalloc``, in its own run.

Usage (from the repo root)::

    uv run python benchmarks/discord_bench.py --data-dir PATH/TO/GI/src/resources/test-data

``ecg0606`` ships with saxpy. ``stdb_308``, ``mitdbx_108`` and
``dutch_power_demand`` come from the jMotif GI repository
(https://github.com/jMotif/GI/tree/master/src/resources/test-data); any of them
missing from ``--data-dir`` is skipped.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import platform
import re
import subprocess
import time
import tracemalloc
import types
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import numpy as np

import saxpy
import saxpy.discord as bf
import saxpy.hotsax as hs
import saxpy.rra as rra
from saxpy.datasets import ecg0606_path
from saxpy.repair import str_to_repair_grammar
from saxpy.sax import sax_via_window

DATASETS = [
    ("ecg0606", None),
    ("stdb_308", "stdb_308.txt"),
    ("mitdbx_108", "mitdbx_108.txt"),
    ("dutch_power", "dutch_power_demand.txt"),
]

SEARCHES = ("brute_force", "hotsax", "rra")


class Probe:
    """Collects search time and distance calls for one algorithm run."""

    def __init__(self) -> None:
        self.search_s = 0.0
        self.calls = 0


@contextlib.contextmanager
def patched(module, name: str, wrapper: Callable) -> Iterator[None]:
    original = getattr(module, name)
    setattr(module, name, wrapper(original))
    try:
        yield
    finally:
        setattr(module, name, original)


def timed(probe: Probe) -> Callable:
    """Wrap a per-discord search function to add its run time to ``probe``."""

    def wrap(fn):
        def inner(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                probe.search_s += time.perf_counter() - t0

        return inner

    return wrap


def rra_counted(probe: Probe) -> Callable:
    """Wrap RRA's per-discord search to add the distance count it returns to ``probe``."""

    def wrap(fn):
        def inner(*args, **kwargs):
            found, calls = fn(*args, **kwargs)
            probe.calls += calls
            return found, calls

        return inner

    return wrap


def brute_force_counted(probe: Probe, n_windows: int) -> Callable:
    """Brute force computes a whole vectorized row of ``n_windows`` distances
    for every candidate still unvisited, so count those."""

    def wrap(fn):
        def inner(series, win_size, global_registry, znorms):
            probe.calls += global_registry.get_unvisited_count() * n_windows
            return fn(series, win_size, global_registry, znorms)

        return inner

    return wrap


def hotsax_with_counter() -> types.ModuleType:
    """A copy of saxpy.hotsax whose per-discord search adds its own
    ``distance_calls`` to ``COUNTED[0]`` before returning."""
    src = inspect.getsource(hs)
    ret = "    return best_so_far_position, float(best_so_far_distance)"
    if src.count(ret) != 1:
        raise RuntimeError("saxpy.hotsax changed shape; update hotsax_with_counter()")
    src = src.replace(ret, "    COUNTED[0] += distance_calls\n" + ret)
    mod = types.ModuleType("hotsax_counted")
    mod.__dict__["COUNTED"] = [0]
    exec(compile(src, hs.__file__, "exec"), mod.__dict__)
    return mod


def run_search(algo: str, series, args, probe: Probe, count: bool) -> list:
    """Run one discord search; time its search phase, and count distances if asked."""
    win, paa, alpha, k, seed = args.win, args.paa, args.alpha, args.discords, args.seed
    with contextlib.ExitStack() as stack:
        if algo == "hotsax":
            stack.enter_context(patched(hs, "find_best_discord_hotsax", timed(probe)))
            if count:
                # HOT-SAX computes some distances in NumPy blocks, without calling
                # euclidean(), so read its own distance_calls counter instead.
                mod = hotsax_with_counter()
                found = mod.find_discords_hotsax(series, win, k, paa, alpha, random_state=seed)
                probe.calls = mod.COUNTED[0]
                return [d[0] for d in found]
            found = hs.find_discords_hotsax(series, win, k, paa, alpha, random_state=seed)
            return [d[0] for d in found]
        if algo == "brute_force":
            stack.enter_context(patched(bf, "find_best_discord_brute_force", timed(probe)))
            # Counting adds no per-distance overhead here, so it is always on.
            n_windows = len(series) - win + 1
            stack.enter_context(
                patched(bf, "find_best_discord_brute_force", brute_force_counted(probe, n_windows))
            )
            found = bf.find_discords_brute_force(series, win, k)
            return [d[0] for d in found]
        if algo == "rra":
            stack.enter_context(patched(rra, "_find_best_rra_discord", timed(probe)))
            if count:
                stack.enter_context(patched(rra, "_find_best_rra_discord", rra_counted(probe)))
            found = rra.find_discords_rra(
                series, win, paa, alpha, num_discords=k, random_state=seed
            )
            return [d.start for d in found]
    raise ValueError(algo)


def best_of(repeats: int, fn: Callable[[], tuple[float, float]]) -> tuple[float, float]:
    """Return (total, search) seconds of the run with the lowest total."""
    runs = [fn() for _ in range(repeats)]
    return min(runs, key=lambda r: r[0])


def measure_search(algo: str, series, args) -> dict:
    # 1) instrumented run: distance calls (and the discords found, for the record)
    probe = Probe()
    found = run_search(algo, series, args, probe, count=True)
    calls = probe.calls

    # 2) timing runs, counters off
    def once() -> tuple[float, float]:
        p = Probe()
        t0 = time.perf_counter()
        run_search(algo, series, args, p, count=False)
        return time.perf_counter() - t0, p.search_s

    total, search = best_of(args.repeats, once)
    row = {
        "calls": calls,
        "total_s": total,
        "prep_s": total - search,
        "search_s": search,
        "us_per_call": search / calls * 1e6 if calls else float("nan"),
        "discords": found,
    }
    if not args.no_memory:
        row["peak_mib"] = peak_mib(lambda: run_search(algo, series, args, Probe(), count=False))
    return row


def measure_simple(fn: Callable[[], object], args) -> dict:
    def once() -> tuple[float, float]:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        return dt, dt

    total, _ = best_of(args.repeats, once)
    row: dict = {"total_s": total}
    if not args.no_memory:
        row["peak_mib"] = peak_mib(fn)
    return row


def peak_mib(fn: Callable[[], object]) -> float:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base, _ = tracemalloc.get_traced_memory()
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return (peak - base) / 2**20


def load(name: str, filename: str | None, data_dir: Path | None):
    if filename is None:
        return np.loadtxt(str(ecg0606_path()), dtype=float).ravel()
    if data_dir is None or not (data_dir / filename).exists():
        return None
    return np.loadtxt(data_dir / filename, dtype=float).ravel()


def environment() -> dict:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        # a run on uncommitted changes must not pass for a run on the commit
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if changed:
            sha += ", with uncommitted changes"
    except (OSError, subprocess.CalledProcessError):
        sha = "unknown"
    cpu = platform.processor() or platform.machine()
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "saxpy": saxpy.__version__,
        "git": sha,
    }


def replace_block(start: str, end: str, text: str) -> Path:
    """Replace the one block between the ``start`` and ``end`` markers in README.md."""
    readme = Path(__file__).resolve().parent.parent / "README.md"
    content = readme.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if len(pattern.findall(content)) != 1:
        raise SystemExit(f"README.md must contain exactly one {start} ... {end} block")
    readme.write_text(pattern.sub(lambda _: f"{start}\n{text}\n{end}", content), encoding="utf-8")
    return readme


def fmt_n(x: int) -> str:
    return f"{x:,}"


def report(results: list[dict], env: dict, args) -> str:
    out = [
        f"saxpy {env['saxpy']} ({env['git']}) · Python {env['python']} · NumPy {env['numpy']}"
        f" · {env['cpu']}",
        f"win={args.win}, paa={args.paa}, alphabet={args.alpha}, discords={args.discords},"
        f" random_state={args.seed}, best of {args.repeats}",
        "",
        "**Distance calls** (algorithmic work):",
        "",
        "| n | dataset | brute-force | HOT-SAX | RRA |",
        "|------:|------------|------------:|--------:|----:|",
    ]
    for r in results:
        bfc = r["brute_force"]["calls"]
        cells = [fmt_n(bfc)]
        for a in ("hotsax", "rra"):
            c = r[a]["calls"]
            cells.append(f"{fmt_n(c)} ({c / bfc:.1%})")
        out.append(f"| {fmt_n(r['n'])} | {r['name']} | " + " | ".join(cells) + " |")

    out += [
        "",
        "**Wall-clock, seconds: total = prep + search; µs = search time per distance call:**",
        "",
        "| n | dataset | SAX via window | RePair | brute-force | HOT-SAX | RRA |",
        "|------:|------------|---------:|-------:|------------:|--------:|----:|",
    ]
    for r in results:
        cells = [f"{r['sax']['total_s']:.2f}", f"{r['repair']['total_s']:.3f}"]
        for a in SEARCHES:
            m = r[a]
            cells.append(
                f"{m['total_s']:.2f} = {m['prep_s']:.2f} + {m['search_s']:.2f}"
                f" ({m['us_per_call']:.2f} µs)"
            )
        out.append(f"| {fmt_n(r['n'])} | {r['name']} | " + " | ".join(cells) + " |")

    if not args.no_memory:
        out += [
            "",
            "**Peak memory, MiB above baseline (`tracemalloc`):**",
            "",
            "| n | dataset | SAX via window | RePair | brute-force | HOT-SAX | RRA |",
            "|------:|------------|---------:|-------:|------------:|--------:|----:|",
        ]
        for r in results:
            cells = [f"{r[a]['peak_mib']:.1f}" for a in ("sax", "repair", *SEARCHES)]
            out.append(f"| {fmt_n(r['n'])} | {r['name']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--data-dir", type=Path, help="directory with the GI test-data files")
    ap.add_argument("--datasets", nargs="*", help="subset of dataset names to run")
    ap.add_argument("--win", type=int, default=100)
    ap.add_argument("--paa", type=int, default=4)
    ap.add_argument("--alpha", type=int, default=4)
    ap.add_argument("--discords", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="random_state for HOT-SAX and RRA")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-memory", action="store_true", help="skip the tracemalloc runs")
    ap.add_argument("--json", type=Path, help="also write raw results here")
    args = ap.parse_args()

    results = []
    for name, filename in DATASETS:
        if args.datasets and name not in args.datasets:
            continue
        series = load(name, filename, args.data_dir)
        if series is None:
            print(f"skipping {name}: {filename} not found in --data-dir")
            continue
        sax_none = sax_via_window(series, args.win, args.paa, args.alpha, nr_strategy="none")
        by_pos = {p: w for w, ps in sax_none.items() for p in ps}
        sax_str = " ".join(by_pos[p] for p in sorted(by_pos))
        row: dict = {"name": name, "n": len(series)}
        row["sax"] = measure_simple(
            partial(sax_via_window, series, args.win, args.paa, args.alpha), args
        )
        row["repair"] = measure_simple(partial(str_to_repair_grammar, sax_str), args)
        for algo in SEARCHES:
            print(f"{name} (n={len(series):,}): {algo} ...", flush=True)
            row[algo] = measure_search(algo, series, args)
        results.append(row)

    env = environment()
    print()
    print(report(results, env, args))
    if args.json:
        args.json.write_text(json.dumps({"env": env, "results": results}, indent=2))


if __name__ == "__main__":
    main()
