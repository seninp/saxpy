"""The rule density curve on the UCR Time Series Anomaly Archive: an exploration.

Does the lowest stretch of the rule density curve (``rule_density.py``) fall on the anomaly?
This script answers on the 250 series of the archive, with the data, the window rule, the time
limit and the scoring rule of ``ucr_anomaly.py``, whose docstring says where the archive is.
It writes its own result file and prints its own tables; the README's block is not touched.

Protocol, fixed before any density curve of an archive series was computed:

* The curve: PAA 4, alphabet 4, numerosity reduction "none"; ``m[s]`` is its mean over the
  window ``[s, s + w)``. Windows within one window of either end of the curve do not count.
* **density, period**: the curve of the test region at the period window. The answer is the
  centre of the window with the lowest ``m``, the first on a tie.
* **density, 100**: the same at window 100.
* **density 8x8, period**: the first method with PAA 8 and alphabet 8. Added before the first
  run on the archive, after the curve of saxpy's ecg0606 sample showed a far deeper valley at
  8 and 8 than at 4 and 4.
* **density ensemble, period**: five curves of the test region at the period window, for the
  (PAA, alphabet) pairs in PAIRS; each ``m`` divided by its median over the windows that
  count, a curve with median 0 left out. The answer is the centre of the window where the mean
  of the divided curves is lowest; means equal to twelve decimals are a tie, which the first
  window wins.
* **density valley, period**: one curve of the whole series. The threshold is the lowest ``m``
  among windows inside the training prefix. The answer is the centre of the window with the
  lowest ``m`` inside the test region if that is below the threshold, and none otherwise.
* A method that gives no answer is wrong; so is a call over the time limit.

Run from the repo root::

    uv run python benchmarks/density_ucr.py run --data .../UCR_Anomaly_FullData --processes 2
    uv run python benchmarks/density_ucr.py report

``run`` appends a row a series, shortest test region first, and skips a series already in the
file. ``report`` compares with the published main run of ``ucr_anomaly.py``
(``benchmarks/results/ucr-anomaly/results-rzking.jsonl``), in which reruns are not applied, and
says so under its last table.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import ucr_anomaly as u
from rule_density import lowest_windows, rule_density, window_means

OUT = "ucr-anomaly-density.jsonl"
PUBLISHED = "benchmarks/results/ucr-anomaly/results-rzking.jsonl"
PAIRS = ((3, 3), (4, 4), (6, 4), (4, 6), (8, 8))  # (PAA, alphabet) of the ensemble
ONE_LINERS = ("argmax |diff|", "argmax movstd(diff, 20)", "argmin movstd(x, 20)")
RIVALS = {  # the published methods each density method is set against, by window
    "period": ("RRA none, period", "HOT-SAX, period"),
    "100": ("RRA none, 100", "HOT-SAX, 100"),
}


def lowest(means, win, first=None, last=None):
    """(start, mean) of the lowest window that counts, or None if no window does."""
    found = lowest_windows(means, win, 1, first, last)
    return found[0] if found else None


def density(test, win, paa=4, alphabet=4):
    found = lowest(window_means(rule_density(test, win, paa, alphabet), win), win)
    return None if found is None else (found[0], win)


def ensemble(test, win):
    divided = []
    for paa, alphabet in PAIRS:
        means = window_means(rule_density(test, win, paa, alphabet), win)
        counting = means[win : len(means) - win]
        if len(counting) and np.median(counting) > 0:
            divided.append(means / np.median(counting))
    if not divided:
        return None
    # rounded, so that two windows whose exact means are equal do not differ in the last bit
    found = lowest(np.round(np.mean(divided, axis=0), 12), win)
    return None if found is None else (found[0], win)


def valley(x, train_end, win):
    means = window_means(rule_density(x, win, 4, 4), win)
    normal = lowest(means, win, last=train_end - win)  # windows inside the training prefix
    found = lowest(means, win, first=max(train_end, win))  # windows inside the test region
    if normal is None or found is None or not found[1] < normal[1]:
        return None
    return found[0], win


def methods(x, train_end, w) -> dict:
    """label -> (call giving (start, length) or None, the offset of that start in the series)."""
    test = x[train_end:]
    return {
        "density, period": (lambda: density(test, w), train_end),
        "density, 100": (lambda: density(test, 100), train_end),
        "density 8x8, period": (lambda: density(test, w, 8, 8), train_end),
        "density ensemble, period": (lambda: ensemble(test, w), train_end),
        "density valley, period": (lambda: valley(x, train_end, w), 0),
    }


def one_series(item) -> dict:
    sid, name, train_end, begin, end, f = item
    x = np.array(f.read_text().split(), dtype=float)
    w = u.period(x[:train_end])
    row = {"id": sid, "name": name, "n": len(x), "train_end": train_end, "begin": begin}
    row |= {"end": end, "window": w, "results": {}}
    for label, (call, offset) in methods(x, train_end, w).items():
        answer, status, seconds = u.timed(call)
        if answer is None and status == "ok":
            status = "no answer"
        row["results"][label] = u.result(answer, status, seconds, offset, begin, end)
    return row


def rows_of(todo: list, processes: int):
    """The rows of the series in ``todo``, in that order, computed ``processes`` at a time."""
    if processes == 1:
        yield from map(one_series, todo)
    else:
        with mp.Pool(processes) as pool:
            yield from pool.imap(one_series, todo)


def run(args) -> None:
    out = Path(args.out)
    done = {row["id"] for row in u.read_jsonl(out)} if out.exists() else set()
    todo = [item for item in u.series(Path(args.data)) if item[0] not in done][: args.limit]
    env = u.run_env(False, args.processes)
    with out.open("a") as sink:
        for row in rows_of(todo, args.processes):
            sink.write(json.dumps(row | {"env": env}) + "\n")
            sink.flush()
            marks = " ".join(
                "Y" if r["correct"] else ("-" if r["status"] == "ok" else "?")
                for r in row["results"].values()
            )
            seconds = sum(r["seconds"] for r in row["results"].values())
            test = row["n"] - row["train_end"]
            print(
                f"{row['id']:3d} {row['name'][:28]:28s} test {test:7d} w {row['window']:4d}"
                f"  {marks}  {seconds:7.1f} s",
                flush=True,
            )


def share(k: int, n: int) -> str:
    return f"{k} ({100 * k / n:.0f}%)" if n else "0"


def table(header: list[str], rows: list[list[str]]) -> None:
    print("\n| " + " | ".join(header) + " |")
    print("|---|" + "---:|" * (len(header) - 1))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def report(args) -> None:
    rows = list({row["id"]: row for row in u.read_jsonl(Path(args.results))}.values())
    if not rows:
        raise SystemExit(f"{args.results} holds no rows")
    published = {row["id"]: row["results"] for row in u.read_jsonl(Path(args.published))}
    labels = list(rows[0]["results"])
    n, env = len(rows), rows[0]["env"]
    print(
        f"{n} of {u.ARCHIVE_SIZE} series; {env['cpu']}, saxpy {env['saxpy']} ({env['git']}), "
        f"{env['processes']} processes at once, {env['time_limit']} s a call"
    )

    def right(label, some) -> int:
        return sum(row["results"][label]["correct"] for row in some)

    def with_status(label, status) -> int:
        return sum(row["results"][label]["status"] == status for row in rows)

    hard = [
        row
        for row in rows
        if row["id"] in published
        and not any(published[row["id"]][k]["correct"] for k in ONE_LINERS)
    ]
    lines = []
    for label in labels:
        seconds = [row["results"][label]["seconds"] for row in rows]
        answered = sum(with_status(label, status) for status in ("ok", "no answer", "not finished"))
        lines.append(
            [
                label,
                share(right(label, rows), n),
                str(with_status(label, "not finished")),
                str(with_status(label, "no answer")),
                str(n - answered),
                share(right(label, hard), len(hard)),
                f"{np.median(seconds):.1f}",
                f"{max(seconds):.1f}",
                f"{sum(seconds):.0f}",
            ]
        )
    header = [
        "Method",
        f"Right, of {n}",
        "Not finished",
        "No answer",
        "Failed with an error",
        f"Right on the {len(hard)} series no one-liner gets right",
        "Seconds a series: median",
        "largest",
        "total",
    ]
    table(header, lines)

    def in_bin(row, lo, hi) -> bool:
        test = row["n"] - row["train_end"]
        return test >= lo and (hi is None or test < hi)

    bins = [(name, [row for row in rows if in_bin(row, lo, hi)]) for name, lo, hi in u.BINS]
    table(
        ["Method", *(f"{name} ({len(some)})" for name, some in bins)],
        [[label, *(share(right(label, some), len(some)) for _, some in bins)] for label in labels],
    )

    both = [row for row in rows if row["id"] in published]
    cases = ((True, True), (True, False), (False, True), (False, False))
    lines = []
    for label in labels:
        for rival in RIVALS["100" if label.endswith(", 100") else "period"]:
            pairs = [
                (row["results"][label]["correct"], published[row["id"]][rival]["correct"])
                for row in both
            ]
            lines.append([label, rival, *(str(pairs.count(case)) for case in cases)])
    header = ["Method", "Against", "Both right", "Only the density method", "Only the other"]
    table([*header, "Neither"], lines)
    print(
        f"\nThe other methods' answers are those of {args.published}, the published main run:"
        f" reruns are not applied, so its counts can differ from the README's table."
        f" {len(both)} of the {n} series are in that file."
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="compute the answers")
    r.add_argument("--data", required=True, help="the folder of the archive's 250 .txt files")
    r.add_argument("--out", default=OUT)
    r.add_argument("--processes", type=int, default=1)
    r.add_argument("--limit", type=int, help="stop after this many series")
    p = sub.add_parser("report", help="print the tables")
    p.add_argument("--results", default=OUT)
    p.add_argument("--published", default=PUBLISHED)
    args = ap.parse_args(argv)
    {"run": run, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
