"""Discord discovery on the UCR Time Series Anomaly Archive (README table).

The archive is ``UCR_TimeSeriesAnomalyDatasets2021.zip`` from
https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ (184,066,400 bytes, md5
11d539351d37c6fe3013e828ab89574a). Its 250 univariate series are the ``.txt`` files in
``AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData/``,
named ``NNN_UCR_Anomaly_<name>_<end of training prefix>_<anomaly begin>_<anomaly end>.txt``;
each has one labelled anomaly, after the training prefix. The script does not download it: check
the md5 of the zip, extract it, and give the script that folder.

Protocol. The windows, lengths, method settings, answer rules and the scoring rule were fixed
before any method saw the labels. Three rules were set after earlier runs had been scored
against the labels: the 600 s time limit (300 s in a first, partial run), the solo rerun of
calls that did not finish under load, and the rerun of MERLIN and MADRID calls on a second
machine, at a limit scaled by the two machines' times for one MERLIN call. The test-region bins
of the second table were chosen after the results were seen.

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
  to some of the files runs a shard. ``rerun`` runs single calls again, one at a time, with the
  same code, at the main run's limit or at ``--time-limit`` on another machine; in the report a
  rerun replaces the main run's result for that call. A rerun on another machine or at another
  limit counts only with its environment recorded, and the report names that machine and
  limit. Of two reruns of one call, the one on the main run's machine counts, else the one in
  the later file. Rows given with ``--check`` are compared with the counted reruns of the same
  calls and never counted; the report gives their answers and, for another machine, the ratio
  of their times to those on the main run's machine.
* The reported MERLIN and MADRID reruns at 1057 s ran alone on a virtual machine on an Intel
  Xeon Platinum 8488C (its environment records 192 CPUs), running one call at a time, with a
  standalone copy of the main run's method code whose limit is a variable
  (``UCR_TIME_LIMIT``); ``rerun --time-limit 1057`` does the same. Three calls already rerun on
  the main run's machine were rerun there too, as checks.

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

``--processes N`` on a run says that N benchmark processes shared the machine; the note under
the table says so. Shards write one file each; concatenate them into one file per part
before ``rerun`` and ``report``. ``rerun`` without ``--call`` reruns every "not finished" call
of the files it is given; run it in the environment of the calls' part, as the commands above
do: ``report`` refuses a rerun that ran another version of the method's library (aeon for MERLIN
and MADRID, saxpy for the rest), or whose first result or window is not the main run's, and a
file with a call in it twice. ``report`` reads result and rerun files (by default the three
files named above), prints the tables, and with ``--update-readme`` replaces the block
between ``<!-- ucr-anomaly:start -->`` and ``<!-- ucr-anomaly:end -->`` in README.md. Every row
records the environment it ran in; ``--env`` supplies it for files written before rows did,
either ``--env FILE``, FILE a JSON object of file name -> environment, or ``--env NAME=FILE``,
FILE the environment of the input file named NAME (a JSON object, such as a one-line
env.jsonl). Input files must have distinct names, and each name is given once. A rerun row
without an environment is taken to be of the main run's machine and code, run alone, unless it
records another limit; an environment without ``processes`` is taken as one process.

The README block's inputs are in ``benchmarks/results/ucr-anomaly/``, listed in PUBLISHED;
``report --published``, run from the repo root, regenerates the block from them, and a test
checks that it does. ``report`` re-scores every stored answer against the labels in its row and
refuses a file whose stored centre or score differs from the script's.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import multiprocessing as mp
import os
import re
import signal
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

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
    if answer is None:
        start = length = p = None
    else:
        start, length = answer[0] + offset, answer[1]
        p = start + length // 2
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
            if worker is not None:  # the aeon methods run in the child process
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
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def rerun(args) -> None:
    global TIME_LIMIT
    TIME_LIMIT = args.time_limit  # timed, Worker.call and run_env read it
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
                json.dumps(
                    {
                        "id": sid,
                        "method": label,
                        "window": w,
                        "first": res0,
                        "rerun": res,
                        "env": env,
                    }
                )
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


# the keys of an environment that a rerun on the main run's machine shares with the main run;
# "processes" is left out: a rerun alone there is still on that machine
SETUP_KEYS = ("cpu", "python", "numpy", "saxpy", "git", "aeon", "time_limit")
# test-region lengths of the second table (label, from, below); chosen after the results were seen
BINS = (
    ("Test region < 40,000 points", 0, 40_000),
    ("≥ 40,000", 40_000, None),
    ("Of these, ≥ 80,000", 80_000, None),
)
ARCHIVE_SIZE = 250  # series in the archive
# the files of the README block, from the repo root: report --published
PUBLISHED_DIR = "benchmarks/results/ucr-anomaly"
CLOUD_DIR = f"{PUBLISHED_DIR}/cloud-2026-12-17"
PUBLISHED = {
    "files": [
        f"{PUBLISHED_DIR}/results-rzking.jsonl",
        f"{PUBLISHED_DIR}/results_rivals-rzking.jsonl",
        f"{PUBLISHED_DIR}/reruns-rra.jsonl",
        f"{PUBLISHED_DIR}/reruns-merlin-sample.jsonl",
        f"{CLOUD_DIR}/reruns-merlin-cloud.jsonl",
    ],
    "check": [f"{CLOUD_DIR}/calib.jsonl"],
    "env": [
        f"{PUBLISHED_DIR}/env-rzking.json",
        f"reruns-merlin-cloud.jsonl={CLOUD_DIR}/env.jsonl",
        f"calib.jsonl={CLOUD_DIR}/env.jsonl",
    ],
}
LIB_NAMES = (("aeon", "aeon"), ("saxpy", "saxpy"), ("python", "Python"), ("numpy", "NumPy"))


class Rerun(NamedTuple):
    row: dict  # id, method, first (the main run's result), rerun (its own)
    env: dict
    on_main: bool  # on the main run's machine, with its code and limit


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def call_name(row: dict) -> str:
    return f"{row['id']}:{row['method']}"


def read_envs(specs: list[str], names: list[str]) -> dict:
    """The environments ``--env`` gives, by file name. Each spec is FILE, a JSON object of file
    name -> environment, or NAME=FILE, FILE holding the environment of the input file named
    NAME (a JSON object, such as a one-line env.jsonl). Each name must be that of an input file
    and given once."""
    envs: dict = {}
    for spec in specs:
        name, sep, path = spec.rpartition("=")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for key, env in ({name: data} if sep else data).items():
            if key not in names:
                raise SystemExit(f"--env {spec}: no input file is named {key}")
            if key in envs:
                raise SystemExit(f"--env {spec}: the environment of {key} is given twice")
            envs[key] = env
    return envs


def verify_score(res: dict, row: dict, where: str) -> None:
    """Refuses a stored result whose centre is not start + length // 2 or whose score is not
    the scoring rule's, against the labels the row carries (begin, end)."""
    start, length = res.get("start"), res.get("length")
    centre = None if start is None or length is None else start + length // 2
    score = res["p"] is not None and correct(res["p"], row["begin"], row["end"])
    if res["p"] != centre or res["correct"] is not score:
        raise SystemExit(
            f"{where}: stored p {res['p']}, correct {res['correct']}; "
            f"the script gives p {centre}, correct {score}"
        )


def in_main_setup(row: dict, env: dict, mains: list[dict]) -> bool:
    """Whether a rerun ran on the main run's machine with its code and limit, alone or not.
    Refuses a rerun that cannot count: its environment lacks the machine, the limit or the
    version of the method's library; that version is not the main run's; or the row records a
    limit other than its environment's."""
    lib = "aeon" if row["method"] in AEON_METHODS else "saxpy"
    missing = [k for k in ("cpu", "time_limit", lib) if k not in env]
    if missing:
        raise SystemExit(f"rerun of {call_name(row)}: its environment lacks {', '.join(missing)}")
    limit = row["rerun"].get("time_limit")
    if limit is not None and limit != env["time_limit"]:
        raise SystemExit(
            f"rerun of {call_name(row)} records a {limit} s limit, "
            f"its environment {env['time_limit']} s"
        )
    if all(env[lib] != e.get(lib) for e in mains):
        raise SystemExit(f"rerun of {call_name(row)} ran {lib} {env[lib]}, not the main run's")
    return any(all(env.get(k) == e.get(k) for k in SETUP_KEYS) for e in mains)


def load(
    paths: list[str], check_paths: list[str], supplied: dict
) -> tuple[list[dict], dict, list[Rerun], list[Rerun], list[Rerun], int]:
    """Rows of the series every result file has, with reruns applied; the environment of each
    part ("saxpy", "aeon"); the reruns counted; the reruns of a call rerun again (not counted);
    the check reruns (never counted); calls still pending a rerun.

    Of two reruns of one call, the one on the main run's machine counts, else the one in the
    later file."""
    files = []
    rerun_rows: list[tuple] = []
    check_rows: list[tuple] = []
    envs: dict[str, list[dict]] = {"saxpy": [], "aeon": []}
    for path in [*paths, *check_paths]:
        rows = read_jsonl(path)
        if not rows:  # a run or rerun that wrote nothing yet
            continue
        keys = [(r["id"], r.get("method")) for r in rows]
        if len(set(keys)) < len(keys):
            raise SystemExit(f"{path}: a call is in the file twice")
        given = supplied.get(Path(path).name)
        if path in check_paths or "rerun" in rows[0]:
            if "rerun" not in rows[0]:
                raise SystemExit(f"--check {path}: not a rerun file")
            sink = check_rows if path in check_paths else rerun_rows
            sink += [(r, r.get("env") or given) for r in rows]
            continue
        files.append({r["id"]: r for r in rows})
        for r in rows:
            for label, res in r["results"].items():
                verify_score(res, r, f"{path}: {r['id']}:{label}")
            env = r.get("env") or given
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
    by_id = {r["id"]: r for r in rows}

    def record(row: dict, env: dict | None) -> Rerun | None:
        """The rerun as counted, None for a series this report does not count."""
        main = by_id.get(row["id"])
        if main is None:
            return None
        res = main["results"].get(row["method"])
        if res is None:
            raise SystemExit(f"rerun of {call_name(row)}: the main run has no such call")
        if row["first"] != res or row.get("window", main["window"]) != main["window"]:
            raise SystemExit(f"rerun of {call_name(row)} is not of this run's call")
        verify_score(row["rerun"], main, f"rerun of {call_name(row)}")
        mains = envs["aeon" if row["method"] in AEON_METHODS else "saxpy"]
        if env is None:  # the rerun files of the main run predate rows recording it
            limit = row["rerun"].get("time_limit")
            if len(mains) != 1 or limit not in (None, mains[0]["time_limit"]):
                raise SystemExit(
                    f"rerun of {call_name(row)} ran at {limit} s, the main run at "
                    f"{' or '.join(str(e['time_limit']) for e in mains)} s; "
                    "give its environment with --env"
                )
            env = mains[0] | {"processes": 1}
        return Rerun(row, env, in_main_setup(row, env, mains))

    counted: dict[tuple, Rerun] = {}
    again = []
    for row, env in rerun_rows:
        new = record(row, env)
        if new is None:
            continue
        key = (row["id"], row["method"])
        old = counted.get(key)
        if old is not None and old.on_main and not new.on_main:
            again.append(new)
            continue
        if old is not None:
            again.append(old)
        counted[key] = new
    checks = []
    for row, env in check_rows:
        new = record(row, env)
        if new is None:
            continue
        if (row["id"], row["method"]) not in counted:
            raise SystemExit(f"check of {call_name(row)}: no counted rerun of that call")
        checks.append(new)
    pending = sum(
        x["status"] == "not finished" and (r["id"], m) not in counted
        for r in rows
        for m, x in r["results"].items()
    )
    for (sid, label), x in counted.items():
        by_id[sid]["results"][label] = x.row["rerun"]
    return rows, envs, list(counted.values()), again, checks, pending


def describe(envs: dict) -> str:
    def one(e: dict) -> str:
        libs = (
            f"aeon {e['aeon']} and " if "aeon" in e else ""
        ) + f"saxpy {e['saxpy']} ({e['git']})"
        return f"on {e['date']}, {e['cpu']}, with {libs}, Python {e['python']}, NumPy {e['numpy']}"

    parts = {"saxpy": "RRA, HOT-SAX and the one-liners", "aeon": "MERLIN and MADRID"}
    return "; ".join(f"{parts[p]} ran {' and '.join(map(one, es))}" for p, es in envs.items() if es)


def answer_of(row: dict) -> tuple:
    return row["rerun"]["status"], row["rerun"]["p"]


def setup_key(x: Rerun) -> str:
    """Reruns on the main run's machine form one group per process count; others, one per
    environment."""
    if x.on_main:
        return f"main, {x.env.get('processes', 1)}"
    return json.dumps(x.env, sort_keys=True)


def machine_roles(envs: dict, reruns: list[Rerun]) -> dict:
    """cpu -> how the note names the machine: "the main run's machine"; "the second machine"
    if the reruns ran on one other machine; with more, each by its CPU."""
    roles = {e["cpu"]: "the main run's machine" for es in envs.values() for e in es}
    others = [cpu for cpu in dict.fromkeys(x.env["cpu"] for x in reruns) if cpu not in roles]
    second = len(others) == 1
    return roles | {cpu: "the second machine" if second else f"the {cpu}" for cpu in others}


def rerun_line(group: list[Rerun], roles: dict) -> str:
    """Where and at what limit a group of counted reruns ran, and how they came out."""
    env, rows = group[0].env, [x.row for x in group]
    processes = env.get("processes", 1)  # rerun runs one call at a time
    how = "alone" if processes == 1 else f"with {processes} processes at once"
    role = roles[env["cpu"]]
    libs = ", ".join(f"{name} {env[k]}" for k, name in LIB_NAMES if k in env)
    if group[0].on_main:
        where = f"{role} at"
    elif role == "the second machine":
        where = f"a second machine, the {env['cpu']} ({libs}), at"
    else:  # the main run's machine with other code or limit, or a machine named by its CPU
        where = f"{role} ({libs}) at"
    all_late = all(r["first"]["status"] == "not finished" for r in rows)
    line = f"Rerun {how} on {where} {env['time_limit']} s: " + plural(len(rows), "call")
    line += " that did not finish" if all_late else ""
    order = [*saxpy_methods(None, None), *AEON_METHODS]
    methods = sorted({r["method"] for r in rows}, key=order.index)
    if len(methods) > 1:
        counts = "; ".join(f"{m}: {sum(r['method'] == m for r in rows)}" for m in methods)
        line += f" ({counts})"
    done = sum(r["rerun"]["status"] == "ok" for r in rows)
    line += f"; {done} finished, {sum(r['rerun']['correct'] for r in rows)} right."
    if "time_limit_basis" in env:
        line += (
            f" The limit came from an earlier timing, recorded as “{env['time_limit_basis']}”; "
            "that timing is not in the input files."
        )
    return line


class Timing(NamedTuple):
    check: dict  # the check rerun's row
    counted: Rerun  # the counted rerun of the same call, on the main run's machine
    ratio: float  # the check's seconds over the counted rerun's


def join_and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def check_line(group: list[Rerun], counted: list[Rerun], roles: dict) -> str:
    """How a group of check reruns compares with the counted reruns of the same calls: answers,
    and for reruns on another machine, times against those on the main run's machine."""
    env, there = group[0].env, roles[group[0].env["cpu"]]
    by_call = {(x.row["id"], x.row["method"]): x for x in counted}
    pairs = [(x.row, by_call[(x.row["id"], x.row["method"])]) for x in group]
    differ = [call_name(c) for c, y in pairs if answer_of(c) != answer_of(y.row)]
    one = len(pairs) == 1
    theirs = ("its counted rerun" if one else "their counted reruns") + (
        " on the main run's machine" if all(y.on_main for _, y in pairs) else ""
    )
    line = f"Check reruns, not counted: {join_and([call_name(c) for c, _ in pairs])} on {there} "
    if not differ:
        line += f"gave the same {'answer' if one else 'answers'} as {theirs}"
    elif len(differ) == len(pairs):
        line += f"gave {'another answer' if one else 'other answers'} than {theirs}"
    else:
        line += f"gave the same answers as {theirs} except on {join_and(differ)}"
    timed = [
        Timing(c, y, c["rerun"]["seconds"] / y.row["rerun"]["seconds"])
        for c, y in pairs
        if y.on_main
        and not group[0].on_main
        and c["rerun"]["status"] == y.row["rerun"]["status"] == "ok"
    ]
    if not timed:
        return line + "."
    ratios = [t.ratio for t in timed]
    each = ", ".join(
        (f"{t.check['id']}: " if len(timed) < len(pairs) else "")
        + f"{t.check['rerun']['seconds']:.1f} s vs {t.counted.row['rerun']['seconds']:.1f} s"
        for t in timed
    )
    limit = env["time_limit"]
    lo, hi = limit / max(ratios), limit / min(ratios)
    line += (
        f", and took {join_and([f'{r:.2f}' for r in ratios])} times as long ({each}). "
        f"By {'this ratio' if len(timed) == 1 else 'these ratios'} the {limit} s limit on {there} "
        "corresponds to "
        + (f"{lo:.0f}" if round(lo) == round(hi) else f"{lo:.0f} to {hi:.0f}")
        + " s on the main run's machine."
    )
    same_place = [
        x.row
        for x in counted
        if (x.env["cpu"], x.env["time_limit"]) == (env["cpu"], env["time_limit"])
    ]
    if not same_place:
        return line + f" No counted rerun ran on {there} at {limit} s."
    base = timed[0].counted.env["time_limit"]
    cut = base * min(ratios)
    right = [r for r in same_place if r["rerun"]["correct"]]
    if not right:
        return line + f" None of the reruns on {there} at {limit} s is right."
    slow = [
        call_name(r) for r in sorted(right, key=lambda r: r["id"]) if r["rerun"]["seconds"] > cut
    ]
    line += (
        f" {len(slow)} of the {plural(len(right), 'right answer')} of the reruns on {there} "
        f"took longer than {cut:.0f} s ({base} s at the smallest ratio) and "
        f"may not have finished in {base} s on the main run's machine"
    )
    return line + (f": {', '.join(slow)}." if slow else ".")


def stuck_lines(
    counted: list[Rerun], again: list[Rerun], checks: list[Rerun], roles: dict
) -> list[str]:
    """Lines on the calls that did not finish when rerun on the main run's machine and were not
    rerun on the machine where other calls of their method had a longer limit."""
    elsewhere = {(x.row["id"], x.row["method"]) for x in [*again, *checks] if not x.on_main}
    lines = []
    for method in dict.fromkeys(x.row["method"] for x in counted):
        stuck = [
            x
            for x in counted
            if x.row["method"] == method
            and x.on_main
            and x.row["rerun"]["status"] == "not finished"
            and (x.row["id"], method) not in elsewhere
        ]
        places = {
            (roles[x.env["cpu"]], x.env["time_limit"])
            for x in counted
            if x.row["method"] == method and not x.on_main
        }
        if not stuck or not places:
            continue
        stuck.sort(key=lambda x: x.row["id"])
        env = stuck[0].env
        processes = env.get("processes", 1)
        how = "alone" if processes == 1 else f"with {processes} processes at once"
        one = len(stuck) == 1
        where = join_and(
            [
                f"{role}, where the other {method} reruns had {limit} s"
                for role, limit in sorted(places)
            ]
        )
        lines.append(
            f"{join_and([call_name(x.row) for x in stuck])} did not finish when rerun {how} on "
            f"the main run's machine at {env['time_limit']} s and {'was' if one else 'were'} not "
            f"rerun on {where}; {'it counts' if one else 'they count'} as not finished."
        )
    return lines


def rerun_note(envs: dict, counted: list[Rerun], again: list[Rerun], checks: list[Rerun]) -> list:
    """Lines on the time limits, where the reruns ran, and the check reruns."""
    mains = [e for es in envs.values() for e in es]
    seconds = " or ".join(map(str, sorted({e["time_limit"] for e in mains})))
    counts = sorted({e.get("processes", 1) for e in mains} - {1})
    loaded = " or ".join(map(str, counts))
    cpus = list(dict.fromkeys(e["cpu"] for e in mains))
    machines = "machines" if len(cpus) > 1 else "machine"
    line = f"Time limit: {seconds} s a call on the main run's {machines}, "
    line += join_and([f"the {cpu}" for cpu in cpus])
    lines = [line + (f", with {loaded} processes at once." if loaded else ".")]
    roles = machine_roles(envs, [*counted, *checks])
    groups: dict[str, list[Rerun]] = {}
    for x in counted:
        groups.setdefault(setup_key(x), []).append(x)
    lines += [rerun_line(g, roles) for g in groups.values()]
    lines += stuck_lines(counted, again, checks, roles)
    if again:
        names = ", ".join(call_name(x.row) for x in sorted(again, key=lambda x: x.row["id"]))
        lines.append(
            "Of two reruns of one call, the one on the main run's machine counts, else the one in "
            f"the later file; not counted: {names}."
        )
    check_groups: dict[str, list[Rerun]] = {}
    for x in sorted(checks, key=lambda x: x.row["id"]):
        check_groups.setdefault(setup_key(x), []).append(x)
    return lines + [check_line(g, counted, roles) for g in check_groups.values()]


def block(
    rows: list[dict],
    envs: dict,
    counted: list[Rerun],
    again: list[Rerun],
    checks: list[Rerun],
    pending: int,
    command: str,
) -> str:
    n = len(rows)
    order = [*saxpy_methods(None, None), *AEON_METHODS]
    methods = sorted(rows[0]["results"], key=lambda m: order.index(m) if m in order else len(order))
    one_liners = [m for m in methods if m.startswith("arg")]
    hard = [r for r in rows if not any(r["results"][m]["correct"] for m in one_liners)]
    loaded = any(e.get("processes", 1) > 1 for es in envs.values() for e in es)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    status = (
        f"Interim: {plural(pending, 'call')} not finished{' under load' if loaded else ''} "
        "and not yet rerun alone"
        if pending
        else "No call is pending a solo rerun"
    )
    out = [
        f"_Generated {stamp} by `uv run {command}`. {describe(envs)}. {status}._",
        "",
        f"| Method | Right, of {n} | Not finished "
        "| IoU where right, median | Length ÷ anomaly length, median |"
        + (f" Right on the {len(hard)} series no one-liner gets right |" if one_liners else ""),
        "|---|---:|---:|---:|---:|" + ("---:|" if one_liners else ""),
    ]
    other: dict[tuple[str, str], int] = {}
    for m in methods:
        res = [(r, r["results"][m]) for r in rows]
        ok = [(r, x) for r, x in res if x["correct"]]
        late = sum(x["status"] == "not finished" for _, x in res)
        for _, x in res:
            if x["status"] not in ("ok", "not finished"):
                other[(m, x["status"])] = other.get((m, x["status"]), 0) + 1
        line = f"| {LABELS.get(m, m)} | {len(ok)} ({len(ok) / n:.0%}) | {late} |"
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
    sizes = [r["n"] - r["train_end"] for r in rows]
    bins = [
        [r for r, t in zip(rows, sizes, strict=True) if lo <= t and (hi is None or t < hi)]
        for _, lo, hi in BINS
    ]
    heads = [f"{label} ({len(b)})" for (label, _, _), b in zip(BINS, bins, strict=True)]
    out += ["", f"| Method | {' | '.join(heads)} |", "|---|" + "---:|" * len(BINS)]
    for m in methods:
        cells = []
        for b in bins:
            k = sum(r["results"][m]["correct"] for r in b)
            cells.append(f"{k} ({k / max(1, len(b)):.0%})")
        out.append(f"| {LABELS.get(m, m)} | {' | '.join(cells)} |")
    notes = [] if n == ARCHIVE_SIZE else [f"Only the {n} series every result file has are counted."]
    if one_liners:
        notes.append(f"A one-line detector is right on {n - len(hard)} of the {n} series.")
    for (m, s), k in sorted(other.items()):
        if s == "skipped":
            what = f"skipped {k} series, where its table of z-normalized windows would exceed 1 GiB"
        else:
            what = f"failed on {k} series ({s})"
        notes.append(f"{LABELS.get(m, m)}: {what}; these count as wrong.")
    notes += rerun_note(envs, counted, again, checks)
    return "\n".join([*out, "", *(f"- {line}" for line in notes)])


def report(args) -> None:
    command = "python benchmarks/ucr_anomaly.py report"
    if args.published:
        if args.files or args.check or args.env:
            raise SystemExit("--published takes no files, --check or --env")
        args.files, args.check, args.env = PUBLISHED["files"], PUBLISHED["check"], PUBLISHED["env"]
        command += " --published"
    paths = args.files or [p for p in (SAXPY_OUT, AEON_OUT, RERUN_OUT) if Path(p).exists()]
    names = [Path(p).name for p in [*paths, *args.check]]
    for name in names:
        if names.count(name) > 1:
            raise SystemExit(f"two input files are named {name}; give them distinct names")
    if args.update_readme:
        command += " --update-readme"
    if not args.published:
        command += "".join(f" {p}" for p in args.files)
        command += "".join(f" --check {p}" for p in args.check)
        command += "".join(f" --env {e}" for e in args.env)
    text = block(*load(paths, args.check, read_envs(args.env, names)), command)
    readme = replace_block(START, END, text) if args.update_readme else None
    print(text)
    if readme is not None:
        print(f"\nupdated {readme}")


def parser() -> argparse.ArgumentParser:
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
    p.add_argument(
        "--time-limit",
        type=int,
        default=TIME_LIMIT,
        help=f"seconds a call (default {TIME_LIMIT}); for another machine, scale it to the "
        "main run's",
    )
    p = sub.add_parser("report", help="print the table; --update-readme writes the README block")
    p.add_argument(
        "files",
        nargs="*",
        help=f"result and rerun files (default {SAXPY_OUT}, {AEON_OUT}, {RERUN_OUT})",
    )
    p.add_argument(
        "--env",
        action="append",
        default=[],
        help="for rows without an environment: FILE, JSON of file name -> environment, or "
        "NAME=FILE, FILE the environment of file NAME; repeatable",
    )
    p.add_argument(
        "--check",
        action="append",
        default=[],
        help="rerun file whose rows are compared with the counted reruns, never counted",
    )
    p.add_argument(
        "--published",
        action="store_true",
        help=f"the files of the README block, in {PUBLISHED_DIR}",
    )
    p.add_argument("--update-readme", action="store_true")
    return ap


def main() -> None:
    # the block has ≥ and –; cp1252 cannot encode ≥, latin-1 neither
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parser().parse_args()
    if args.command == "report":
        report(args)
    elif args.command == "rerun":
        rerun(args)
    else:
        run(args, aeon=args.command == "run-aeon")


if __name__ == "__main__":
    main()
