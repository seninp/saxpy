"""Discord discovery on the UCR Time Series Anomaly Archive (README table).

The archive is ``UCR_TimeSeriesAnomalyDatasets2021.zip`` from
https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ (184,066,400 bytes, md5
11d539351d37c6fe3013e828ab89574a). Its 250 univariate series are the ``.txt`` files in
``AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData/``,
named ``NNN_UCR_Anomaly_<name>_<end of training prefix>_<anomaly begin>_<anomaly end>.txt``;
each has one labelled anomaly, after the training prefix. The script does not download it: check
the md5 of the zip, extract it, and give the script that folder.

Protocol. The windows, lengths, method settings, answer rules and the scoring rule were fixed
before any method saw the labels. Two rules came later, after earlier runs had seen them: the
time limit (300 s in a first, partial run) and the solo rerun of calls that did not finish
under load.

* Each method gives one answer for a series: the centre of its top discord, searched for in
  the test region only (the points after the training prefix), or of its one interval.
  The interval's start and length are recorded too; they do not enter the score.
* Scoring, Wu and Keogh's rule from the archive: with L = end - begin + 1, an answer P is
  correct if min(begin - L, begin - 100) < P < max(end + L, end + 100).
* The window comes from the training prefix alone ("period"): the lag of the highest
  autocorrelation peak after the autocorrelation first goes below 0, within lags 10 to
  min(1000, a third of the prefix), over the first 20,000 points; 100 when there is none.
  Second rule: 100 for every series.
* RRA (saxpy): PAA 4, alphabet 4, ``nr_strategy`` "none" and "exact" at the period window,
  "none" at window 100; top discord of the test region.
* HOT-SAX (saxpy): PAA 3, alphabet 3, at both windows; top discord of the test region;
  skipped (and wrong) when its table of z-normalized windows would exceed 1 GiB.
* Three one-line detectors on the test region: ``argmax(abs(diff(x)))``,
  ``argmax(movstd(diff(x), 20))`` and ``argmin(movstd(x, 20))``.
* Lengths: from lo = max(8, w // 2) to hi = 2w, w the period window, hi capped by what each
  method accepts (half the test region for MERLIN, the shorter of prefix and test region for
  MADRID). MERLIN: 16 evenly spaced, rounded, duplicates removed. MADRID: from lo to hi in steps
  of max(1, (hi - lo) // 15).
* MERLIN (aeon): its DRAG search (``MERLIN._find_index``, with the radius schedule of
  ``MERLIN._predict``) at each length on the test region. The answer is the centre of the
  discord with the largest distance divided by the square root of its length.
* MADRID (aeon): ``predict_discords`` on the whole series, the training prefix as its
  warm-up. The answer is the centre of its ``best_interval``.
* A call over TIME_LIMIT seconds is "not finished" and counts as wrong. RRA and HOT-SAX are
  interrupted by an alarm; MERLIN and MADRID run in a child process that is killed.
* Series run shortest test region first. Results are appended a row at a time, and a series
  already in the file is skipped, so a run can be stopped and continued; a folder of symlinks
  to some of the files runs a shard. ``rerun`` runs single calls again, alone on the machine,
  with the same code and limit; in the report a rerun replaces the main run's result for that
  call.

Run from the repo root, without ``python -I`` (the script imports ``discord_bench`` from its
folder); saxpy alone for its methods, aeon in a throwaway environment. The reported run had
the four thread variables at 1 and pinned each process to a core with ``taskset``::

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
    uv run python benchmarks/ucr_anomaly.py run-saxpy DATA
    uv run --no-project --with . --with aeon==1.6.0 python benchmarks/ucr_anomaly.py run-aeon DATA
    uv run python benchmarks/ucr_anomaly.py rerun DATA ucr-anomaly-saxpy.jsonl
    uv run --no-project --with . --with aeon==1.6.0 python benchmarks/ucr_anomaly.py \\
        rerun DATA ucr-anomaly-aeon.jsonl
    uv run python benchmarks/ucr_anomaly.py report --update-readme

``--processes N`` on a run says that N benchmark processes shared the machine; the stamp then
calls its seconds inflated. Shards write one file each; concatenate them into one file per part
before ``rerun`` and ``report``. ``rerun`` without ``--call`` reruns every "not finished" call
of the files it is given; run it in the environment of the calls' part, as the commands above
do, or ``report`` refuses the rerun. ``report`` reads result and rerun files (by default the
three files named above), prints the table, and with ``--update-readme`` replaces the block
between ``<!-- ucr-anomaly:start -->`` and ``<!-- ucr-anomaly:end -->`` in README.md. Every row
records the environment it ran in; ``--env`` supplies it for files written before rows did.
"""

from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import re
import signal
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from discord_bench import environment, replace_block

from saxpy.hotsax import find_discords_hotsax
from saxpy.rra import find_discords_rra

START, END = "<!-- ucr-anomaly:start -->", "<!-- ucr-anomaly:end -->"
TIME_LIMIT = 600
HOTSAX_TABLE_LIMIT = 1 << 30  # bytes of z-normalized windows HOT-SAX builds up front
SAXPY_OUT = "ucr-anomaly-saxpy.jsonl"
AEON_OUT = "ucr-anomaly-aeon.jsonl"
RERUN_OUT = "ucr-anomaly-reruns.jsonl"
AEON_METHODS = ("MERLIN", "MADRID")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
# table labels; the one-liners are named by what they compute
LABELS = {
    "argmax |diff|": "`argmax(abs(diff(x)))`",
    "argmax movstd(diff, 20)": "`argmax(movstd(diff(x), 20))`",
    "argmin movstd(x, 20)": "`argmin(movstd(x, 20))`",
}


def period(train) -> int:
    x = np.asarray(train[:20000], dtype=float)
    x = x - x.mean()
    n = len(x)
    if not x.any():
        return 100
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    max_lag = min(1000, n // 3)
    below = np.flatnonzero(acf[:max_lag] < 0)
    if not len(below):
        return 100
    start = max(10, int(below[0]))
    seg = acf[start:max_lag]
    peaks = np.flatnonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])) + 1
    if not len(peaks):
        return 100
    return int(start + peaks[np.argmax(seg[peaks])])


def moving_sd(x, k=20):
    return np.lib.stride_tricks.sliding_window_view(x, k).std(axis=1)


def correct(p, begin, end) -> bool:
    length = end - begin + 1
    return min(begin - length, begin - 100) < p < max(end + length, end + 100)


# ---- saxpy's methods and the one-liners: in this process, under an alarm ----


def rra(test, win, nr):
    found = find_discords_rra(test, win, 4, 4, nr_strategy=nr, num_discords=1)
    return None if not found else (int(found[0].start), int(found[0].length))


def hotsax(test, win):
    if (len(test) - win + 1) * win * 8 > HOTSAX_TABLE_LIMIT:
        return "skipped"
    found = find_discords_hotsax(test, win, num_discords=1, paa_size=3, alphabet_size=3)
    return None if not found else (int(found[0][0]), win)


def saxpy_methods(test, w) -> dict:
    """label -> call giving (start in the test region, length)."""
    return {
        "RRA none, period": lambda: rra(test, w, "none"),
        "RRA exact, period": lambda: rra(test, w, "exact"),
        "RRA none, 100": lambda: rra(test, 100, "none"),
        "HOT-SAX, period": lambda: hotsax(test, w),
        "HOT-SAX, 100": lambda: hotsax(test, 100),
        "argmax |diff|": lambda: (int(np.argmax(np.abs(np.diff(test)))), 1),
        "argmax movstd(diff, 20)": lambda: (int(np.argmax(moving_sd(np.diff(test)))) + 10, 1),
        "argmin movstd(x, 20)": lambda: (int(np.argmin(moving_sd(test))) + 10, 1),
    }


class TimeUp(Exception):
    pass


def alarm(signum, frame):
    raise TimeUp


def timed(f):
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(TIME_LIMIT)
    t0 = time.perf_counter()
    try:
        answer, status = f(), "ok"
    except TimeUp:
        answer, status = None, "not finished"
    except Exception as e:  # noqa: BLE001 - a method that fails on a series is a result
        answer, status = None, f"{type(e).__name__}: {str(e)[:80]}"
    finally:
        signal.alarm(0)
    if answer == "skipped":
        answer, status = None, "skipped"
    return answer, status, round(time.perf_counter() - t0, 3)


# ---- aeon's MERLIN and MADRID: in a child process, killed at the limit ----


def lengths(w: int, cap: int) -> list[int]:
    lo = max(8, w // 2)
    hi = max(lo, min(2 * w, cap))
    return sorted({int(round(v)) for v in np.linspace(lo, hi, 16)})


def merlin(test, ls):
    """((start in the test region, length), seconds), or (None, seconds) when no length gives
    a discord."""
    from aeon.anomaly_detection.series.distance_based import MERLIN

    x = np.ascontiguousarray(test, dtype=float)
    det = MERLIN(min_length=ls[0], max_length=ls[-1])
    dist, idx = np.full(len(ls), -1.0), np.full(len(ls), -1)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        idx[0], dist[0] = det._find_index(x, ls[0], 2 * np.sqrt(ls[0]), np.multiply, 0.5)
        for i in range(1, min(5, len(ls))):
            idx[i], dist[i] = det._find_index(x, ls[i], dist[i - 1] * 0.99, np.multiply, 0.99)
        for i in range(min(5, len(ls)), len(ls)):
            m, s = np.mean(dist[i - 5 : i]), np.std(dist[i - 5 : i])
            idx[i], dist[i] = det._find_index(x, ls[i], m - 2 * s, np.subtract, s)
    seconds = time.perf_counter() - t0
    found = [
        (d / np.sqrt(m), int(i), int(m)) for i, d, m in zip(idx, dist, ls, strict=True) if i > -1
    ]
    if not found:
        return None, seconds
    _, start, m = max(found)
    return (start, m), seconds


def madrid(x, train_end, ls):
    """((start in the whole series, length), seconds)."""
    from aeon.anomaly_detection.series.distance_based import MADRID

    step = max(1, (ls[-1] - ls[0]) // 15)
    det = MADRID(min_length=ls[0], max_length=ls[-1], step_size=step, train_test_split=train_end)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start, end = det.predict_discords(np.ascontiguousarray(x, dtype=float))["best_interval"]
    return (int(start), int(end) - int(start)), time.perf_counter() - t0


def aeon_calls(x, train_end, w) -> dict:
    """label -> (function, its arguments, offset of its start in the whole series)."""
    test = x[train_end:]
    return {
        "MERLIN": (merlin, (test, lengths(w, len(test) // 2)), train_end),
        "MADRID": (madrid, (x, train_end, lengths(w, min(train_end, len(test)))), 0),
    }


class Worker:
    """One child process, replaced when a call has to be killed."""

    def __init__(self):
        self.pool = mp.get_context("spawn").Pool(1)

    def call(self, f, *args):
        t0 = time.perf_counter()
        try:
            answer, seconds = self.pool.apply_async(f, args).get(TIME_LIMIT)
            return answer, "ok", round(seconds, 3)
        except mp.TimeoutError:
            self.pool.terminate()
            self.pool = mp.get_context("spawn").Pool(1)
            return None, "not finished", round(time.perf_counter() - t0, 3)
        except Exception as e:  # noqa: BLE001 - a method that fails on a series is a result
            return None, f"{type(e).__name__}: {str(e)[:80]}", round(time.perf_counter() - t0, 3)


# ---- running ----


def parse(f: Path) -> tuple:
    """(id, name, train_end, begin, end, file) from the file name."""
    m = re.fullmatch(r"(\d+)_UCR_Anomaly_(.+)_(\d+)_(\d+)_(\d+)\.txt", f.name)
    if m is None:
        raise SystemExit(f"not an archive file name: {f.name}")
    return int(m[1]), m[2], int(m[3]), int(m[4]), int(m[5]), f


def series(data: Path) -> list[tuple]:
    """(id, name, train_end, begin, end, file), shortest test region first."""
    found = [parse(f) for f in sorted(data.glob("*.txt"))]
    sizes = {s[0]: len(s[5].read_text().split()) - s[2] for s in found}
    found.sort(key=lambda s: sizes[s[0]])
    return found


def result(answer, status, seconds, offset, begin, end) -> dict:
    start, length = (None, None) if answer is None else (answer[0] + offset, answer[1])
    p = None if answer is None else start + length // 2
    return {
        "p": p,
        "start": start,
        "length": length,
        "status": status,
        "seconds": seconds,
        "correct": bool(p is not None and correct(p, begin, end)),
    }


def run_env(aeon: bool, processes: int) -> dict:
    env = {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        **environment(),
        "time_limit": TIME_LIMIT,
        "processes": processes,
        "threads": {v: os.environ.get(v) for v in THREAD_VARS},
    }
    if aeon:
        env["aeon"] = version("aeon")
    return env


def run(args, aeon: bool) -> None:
    out = Path(args.out or (AEON_OUT if aeon else SAXPY_OUT))
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    env = run_env(aeon, args.processes)
    worker, ran = (Worker() if aeon else None), 0
    with out.open("a") as sink:
        for sid, name, train_end, begin, end, f in series(Path(args.data)):
            if sid in done:
                continue
            if args.limit is not None and ran >= args.limit:
                break
            x = np.array(f.read_text().split(), dtype=float)
            test = x[train_end:]
            w = period(x[:train_end])
            row = {"id": sid, "name": name, "n": len(x), "train_end": train_end, "begin": begin}
            row |= {"end": end, "window": w}
            results = {}
            if aeon:
                calls = aeon_calls(x, train_end, w)
                for key, (_, a, _) in calls.items():
                    ls = a[-1]
                    row[f"lengths_{key.lower()}"] = [ls[0], ls[-1], len(ls)]
                for label, (f_method, a, offset) in calls.items():
                    answer, status, seconds = worker.call(f_method, *a)
                    results[label] = result(answer, status, seconds, offset, begin, end)
            else:
                for label, f_method in saxpy_methods(test, w).items():
                    answer, status, seconds = timed(f_method)
                    results[label] = result(answer, status, seconds, train_end, begin, end)
            row |= {"results": results, "env": env}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            ran += 1
            marks = " ".join(
                "Y" if r["correct"] else ("-" if r["status"] == "ok" else "?")
                for r in results.values()
            )
            secs = " ".join(f"{r['seconds']:7.1f}" for r in results.values())
            print(
                f"{sid:3d} {name[:28]:28s} test {len(test):7d} w {w:4d}  {marks}  {secs} s",
                flush=True,
            )
    if worker is not None:
        worker.pool.terminate()


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def rerun(args) -> None:
    out = Path(args.out)
    first, order = {}, []
    for path in args.results:
        for row in read_jsonl(path):
            for label, res in row["results"].items():
                first[(row["id"], label)] = (row, res)
                if res["status"] == "not finished":
                    order.append((row["n"] - row["train_end"], row["id"], label))
    if args.call:
        calls = [(int(c.split(":", 1)[0]), c.split(":", 1)[1]) for c in args.call]
    else:  # every call that did not finish, shortest test region first
        calls = [(sid, label) for _, sid, label in sorted(order)]
    files = {int(f.name.split("_")[0]): f for f in Path(args.data).glob("*.txt")}
    done = {(r["id"], r["method"]) for r in read_jsonl(out)} if out.exists() else set()
    env = run_env(any(label in AEON_METHODS for _, label in calls), 1)
    worker = None
    with out.open("a") as sink:
        for sid, label in calls:
            if (sid, label) in done:
                continue
            row, res0 = first[(sid, label)]
            _, _, train_end, begin, end, _ = parse(files[sid])
            x = np.array(files[sid].read_text().split(), dtype=float)
            w = period(x[:train_end])
            assert w == row["window"], (sid, w, row["window"])
            if label in AEON_METHODS:
                worker = worker or Worker()
                f_method, a, offset = aeon_calls(x, train_end, w)[label]
                answer, status, seconds = worker.call(f_method, *a)
            else:
                answer, status, seconds = timed(saxpy_methods(x[train_end:], w)[label])
                offset = train_end
            res = result(answer, status, seconds, offset, begin, end)
            sink.write(
                json.dumps({"id": sid, "method": label, "first": res0, "rerun": res, "env": env})
                + "\n"
            )
            sink.flush()
            print(
                f"{sid:3d} {label:18s} first {res0['status']:12s} {res0['seconds']:7.1f} s "
                f"{'Y' if res0['correct'] else '-'} | rerun {status:12s} {seconds:7.1f} s "
                f"{'Y' if res['correct'] else '-'}",
                flush=True,
            )
    if worker is not None:
        worker.pool.terminate()


# ---- the report ----


def iou(x, begin, end):
    inter = max(0, min(x["start"] + x["length"], end + 1) - max(x["start"], begin))
    return inter / (x["length"] + (end - begin + 1) - inter)


def med(v):
    """The upper median, as the first report did."""
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def same_setup(a: dict, b: dict) -> bool:
    keys = ("cpu", "python", "numpy", "saxpy", "git", "aeon", "time_limit")
    return all(a.get(k) == b.get(k) for k in keys)


def load(paths: list[str], env_file: str | None) -> tuple[list[dict], dict, list[dict], int]:
    """Rows of the series every result file has, with reruns applied; the environment of each
    part ("saxpy", "aeon"); the rerun rows applied; calls still pending a rerun."""
    fallback = json.loads(Path(env_file).read_text()) if env_file else {}
    files, reruns = [], {}
    envs: dict[str, list[dict]] = {"saxpy": [], "aeon": []}
    for path in paths:
        rows = read_jsonl(path)
        if not rows:  # a run or rerun that wrote nothing yet
            continue
        if "rerun" in rows[0]:
            reruns |= {(r["id"], r["method"]): r for r in rows}
            continue
        files.append({r["id"]: r for r in rows})
        for r in rows:
            env = r.get("env") or fallback.get(Path(path).name)
            if env is None:
                raise SystemExit(f"{path}: rows carry no environment; give it with --env")
            part = "aeon" if AEON_METHODS[0] in r["results"] else "saxpy"
            if env not in envs[part]:
                envs[part].append(env)
    common = sorted(set.intersection(*(set(f) for f in files))) if files else []
    if not common:
        raise SystemExit("no series in common")
    rows = []
    for sid in common:
        merged = {k: v for k, v in files[0][sid].items() if k != "env"}
        merged["results"] = {}
        for f in files:
            merged["results"].update(f[sid]["results"])
        rows.append(merged)
    applied = []
    for r in rows:
        for label, res in r["results"].items():
            again = reruns.get((r["id"], label))
            if again is not None:
                if again["first"] != res:
                    raise SystemExit(f"rerun of {r['id']}:{label} is not of this run's result")
                part = "aeon" if label in AEON_METHODS else "saxpy"
                if "env" in again and not any(same_setup(again["env"], e) for e in envs[part]):
                    raise SystemExit(f"rerun of {r['id']}:{label} ran in another setup")
                r["results"][label] = again["rerun"]
                applied.append(again)
    pending = sum(
        x["status"] == "not finished" and (r["id"], m) not in reruns
        for r in rows
        for m, x in r["results"].items()
    )
    return rows, envs, applied, pending


def describe(envs: dict) -> str:
    def one(e: dict) -> str:
        libs = (
            f"aeon {e['aeon']} and " if "aeon" in e else ""
        ) + f"saxpy {e['saxpy']} ({e['git']})"
        return f"on {e['date']}, {e['cpu']}, with {libs}, Python {e['python']}, NumPy {e['numpy']}"

    parts = {"saxpy": "RRA, HOT-SAX and the one-liners", "aeon": "MERLIN and MADRID"}
    return "; ".join(f"{parts[p]} ran {' and '.join(map(one, es))}" for p, es in envs.items() if es)


def block(rows: list[dict], envs: dict, applied: list[dict], pending: int, command: str) -> str:
    n = len(rows)
    order = [*saxpy_methods(None, None), *AEON_METHODS]
    methods = sorted(rows[0]["results"], key=lambda m: order.index(m) if m in order else len(order))
    one_liners = [m for m in methods if m.startswith("arg")]
    hard = [r for r in rows if not any(r["results"][m]["correct"] for m in one_liners)]
    all_envs = [e for es in envs.values() for e in es]
    limits = sorted({e["time_limit"] for e in all_envs})
    loaded = sorted({e["processes"] for e in all_envs if e["processes"] > 1})
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    status = (
        f"Interim: {pending} calls not finished{' under load' if loaded else ''} "
        "and not yet rerun alone"
        if pending
        else "No call is pending a solo rerun"
    )
    out = [
        f"_Generated {stamp} by `uv run {command}`. {describe(envs)}. "
        f"Time limit {' and '.join(map(str, limits))} s a call. {status}._",
        "",
        f"| Method | Right, of {n} | Share | Not finished | Seconds, median "
        "| IoU where right, median | Length / anomaly, median |"
        + (f" Right on the {len(hard)} series no one-liner gets right |" if one_liners else ""),
        "|---|---:|---:|---:|---:|---:|---:|" + ("---:|" if one_liners else ""),
    ]
    other: dict[tuple[str, str], int] = {}
    for m in methods:
        res = [(r, r["results"][m]) for r in rows]
        ok = [(r, x) for r, x in res if x["correct"]]
        late = sum(x["status"] == "not finished" for _, x in res)
        for _, x in res:
            if x["status"] not in ("ok", "not finished"):
                other[(m, x["status"])] = other.get((m, x["status"]), 0) + 1
        line = f"| {LABELS.get(m, m)} | {len(ok)} | {len(ok) / n:.0%} | {late} "
        line += f"| {med([x['seconds'] for _, x in res]):.2f} |"
        if m in one_liners or not ok or ok[0][1].get("length") is None:
            line += " – | – |"
        else:
            ious = [iou(x, r["begin"], r["end"]) for r, x in ok]
            ratio = [x["length"] / (r["end"] - r["begin"] + 1) for r, x in ok]
            line += f" {med(ious):.2f} | {med(ratio):.2f} |"
        if one_liners:
            right = sum(r["results"][m]["correct"] for r in hard)
            line += " – |" if m in one_liners else f" {right} ({right / max(1, len(hard)):.0%}) |"
        out.append(line)
    notes = [] if n == 250 else [f"Only the {n} series every result file has are counted."]
    if one_liners:
        notes.append(f"A one-line detector is right on {n - len(hard)} of the {n} series.")
    for (m, s), k in sorted(other.items()):
        if s == "skipped":
            what = f"skipped {k} series, where its table of z-normalized windows would exceed 1 GiB"
        else:
            what = f"failed on {k} series ({s})"
        notes.append(f"{LABELS.get(m, m)}: {what}; these count as wrong.")
    if loaded:
        notes.append(
            f"Seconds were measured with {' or '.join(map(str, loaded))} processes at once and "
            "are inflated, until a solo timing pass replaces them"
            + (f"; the {len(applied)} calls rerun alone were timed alone." if applied else ".")
        )
    return "\n".join([*out, "", " ".join(notes)])


def report(args) -> None:
    paths = args.files or [p for p in (SAXPY_OUT, AEON_OUT, RERUN_OUT) if Path(p).exists()]
    command = "python benchmarks/ucr_anomaly.py report"
    if args.update_readme:
        command += " --update-readme"
    command += "".join(f" {Path(p).name}" for p in args.files)
    command += f" --env {Path(args.env).name}" if args.env else ""
    text = block(*load(paths, args.env), command)
    print(text)
    if args.update_readme:
        print(f"\nupdated {replace_block(START, END, text)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, out in (("run-saxpy", SAXPY_OUT), ("run-aeon", AEON_OUT)):
        p = sub.add_parser(name, help=f"run the {name[4:]} methods; append to {out}")
        p.add_argument("data", help="folder of the archive's .txt files (or a shard of them)")
        p.add_argument("--out", help=f"results file (default {out})")
        p.add_argument("--limit", type=int, help="stop after this many new series")
        p.add_argument(
            "--processes",
            type=int,
            default=1,
            help="benchmark processes running at once, for the stamp",
        )
    p = sub.add_parser("rerun", help="rerun single calls alone; append to the --out file")
    p.add_argument("data", help="folder of the archive's .txt files")
    p.add_argument("results", nargs="+", help="results files the calls come from")
    p.add_argument("--out", default=RERUN_OUT, help=f"rerun file (default {RERUN_OUT})")
    p.add_argument(
        "--call", action="append", help='"id:method" to rerun; default every "not finished" call'
    )
    p = sub.add_parser("report", help="print the table; --update-readme writes the README block")
    p.add_argument(
        "files",
        nargs="*",
        help=f"result and rerun files (default {SAXPY_OUT}, {AEON_OUT}, {RERUN_OUT})",
    )
    p.add_argument("--env", help="JSON: results file name -> environment, for rows without one")
    p.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()
    if args.command == "report":
        report(args)
    elif args.command == "rerun":
        rerun(args)
    else:
        run(args, aeon=args.command == "run-aeon")


if __name__ == "__main__":
    main()
