"""Measure RRA search time for several ``span_cache_mb`` budgets (README §6.0 table).

Search time is the time spent inside the per-discord ``_find_best_rra_discord`` call, as in
``discord_bench.py``; each cell is the best of ``--repeats`` runs. Every budget must find the
same discords (the cache changes only time and memory); the script stops if one does not.

Usage (from the repo root)::

    uv run python benchmarks/span_budget.py --data-dir PATH/TO/GI/src/resources/test-data
    uv run python benchmarks/span_budget.py --data-dir ... --update-readme

``--update-readme`` replaces the block between ``<!-- span-budget:start -->`` and
``<!-- span-budget:end -->`` in README.md with the new table.
"""

from __future__ import annotations

import argparse
import datetime
import re
from pathlib import Path

from discord_bench import Probe, environment, load, patched, timed

import saxpy.rra as rra

DATASETS = [("stdb_308", "stdb_308.txt"), ("dutch_power", "dutch_power_demand.txt")]
BUDGETS = [0, 8, 16, 64, 256]
README = Path(__file__).resolve().parent.parent / "README.md"
START, END = "<!-- span-budget:start -->", "<!-- span-budget:end -->"


def search_seconds(series, budget: int, args) -> tuple[float, list]:
    probe = Probe()
    with patched(rra, "_find_best_rra_discord", timed(probe)):
        found = rra.find_discords_rra(
            series,
            args.win,
            args.paa,
            args.alpha,
            num_discords=args.discords,
            random_state=args.seed,
            span_cache_mb=budget,
        )
    return probe.search_s, [(d.start, d.end) for d in found]


def label(budget: int) -> str:
    if budget == 0:
        return "0 (off)"
    if budget == rra.DEFAULT_SPAN_CACHE_MB:
        return f"{budget} (default)"
    return str(budget)


def table(results: dict, names: list[str], env: dict, args, command: str) -> str:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out = [
        f"_Generated {stamp} by `{command}` (saxpy {env['saxpy']} ({env['git']}), "
        f"Python {env['python']}, NumPy {env['numpy']}, {env['cpu']}; "
        f"win={args.win}, paa={args.paa}, alphabet={args.alpha}, "
        f"{args.discords} discords, random_state={args.seed}, best of {args.repeats})._",
        "",
        "| `span_cache_mb` | " + " | ".join(f"{n} search" for n in names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for b in BUDGETS:
        out.append(f"| {label(b)} | " + " | ".join(f"{results[n][b]:.1f} s" for n in names) + " |")
    return "\n".join(out)


def update_readme(block: str) -> None:
    text = README.read_text()
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    if len(pattern.findall(text)) != 1:
        raise SystemExit(f"README.md must contain exactly one {START} ... {END} block")
    README.write_text(pattern.sub(lambda _: f"{START}\n{block}\n{END}", text))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--data-dir", type=Path, required=True, help="GI test-data directory")
    ap.add_argument("--win", type=int, default=100)
    ap.add_argument("--paa", type=int, default=4)
    ap.add_argument("--alpha", type=int, default=4)
    ap.add_argument("--discords", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()

    results: dict[str, dict[int, float]] = {}
    names = []
    for name, filename in DATASETS:
        series = load(name, filename, args.data_dir)
        if series is None:
            raise SystemExit(f"{filename} not found in {args.data_dir}")
        names.append(name)
        results[name] = {}
        reference = None
        for budget in BUDGETS:
            times = []
            for _ in range(args.repeats):
                t, found = search_seconds(series, budget, args)
                times.append(t)
                if reference is None:
                    reference = found
                elif found != reference:
                    raise SystemExit(
                        f"{name}: span_cache_mb={budget} found {found}, not {reference}"
                    )
            results[name][budget] = min(times)
            runs = ", ".join(f"{t:.2f}" for t in times)
            print(f"{name} (n={len(series):,}) span_cache_mb={budget}: {runs} s", flush=True)

    command = "uv run python benchmarks/span_budget.py --data-dir <GI test-data>"
    if args.update_readme:
        command += " --update-readme"
    block = table(results, names, environment(), args, command)
    print()
    print(block)
    if args.update_readme:
        update_readme(block)
        print(f"\nupdated {README}")


if __name__ == "__main__":
    main()
