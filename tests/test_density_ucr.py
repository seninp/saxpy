"""Tests of benchmarks/density_ucr.py: the five methods, the run and the report."""

from __future__ import annotations

import json
import signal
import sys
import time
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from saxpy import ecg0606_path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import density_ucr as d  # noqa: E402
import ucr_anomaly as u  # noqa: E402

# ucr_anomaly.timed, which sets the time limit of a call, needs SIGALRM; Windows has none, so
# `density_ucr.py run` needs a Unix ("report" does not)
needs_alarm = pytest.mark.skipif(
    not hasattr(signal, "SIGALRM"),
    reason="the benchmark's time limit uses SIGALRM, which this platform lacks",
)


def test_the_alarm_tests_skip_only_where_there_is_no_alarm() -> None:
    # fails if the mark is edited to skip the three tests everywhere, or nowhere
    assert needs_alarm.mark.args == (not hasattr(signal, "SIGALRM"),)


def with_curves(monkeypatch, curves: dict) -> None:
    """Make rule_density return the curve given for its (PAA, alphabet), whatever the series."""

    def fake(series, win, paa=4, alphabet=4, *rest):
        return np.asarray(curves[(paa, alphabet)])

    monkeypatch.setattr(d, "rule_density", fake)


def curve(length: int, low: dict, level: int = 10) -> list[int]:
    """A flat curve at ``level`` with the given positions set lower."""
    values = [level] * length
    for position, value in low.items():
        values[position] = value
    return values


def test_density_answers_with_the_lowest_window_away_from_the_ends(monkeypatch) -> None:
    # window 2 on 12 points: starts 2 to 8 count; the dip at 0 is at an end
    with_curves(monkeypatch, {(4, 4): curve(12, {0: 0, 1: 0, 6: 3})})
    assert d.density(np.zeros(12), 2) == (5, 2)  # windows 5 and 6 both hold the dip; the first
    with_curves(monkeypatch, {(4, 4): curve(5, {2: 0})})
    assert d.density(np.zeros(5), 2) is None  # no window is a window away from both ends
    with_curves(monkeypatch, {(4, 4): curve(12, {6: 3}), (8, 8): curve(12, {4: 3})})
    assert d.density(np.zeros(12), 1, 8, 8) == (4, 1)  # the curve of the pair that was asked for


def test_the_ensemble_divides_each_curve_by_its_median_and_skips_a_flat_zero(monkeypatch) -> None:
    curves = dict.fromkeys(d.PAIRS, curve(12, {}))
    curves[(3, 3)] = curve(12, {5: 80}, level=100)  # 20% down at 5 after division
    curves[(8, 8)] = curve(12, {7: 5})  # 50% down at 7: the lowest mean
    curves[(4, 6)] = [0] * 12  # median 0: left out, or the division would fail
    with_curves(monkeypatch, curves)
    assert d.ensemble(np.zeros(12), 1) == (7, 1)
    curves[(3, 3)] = curve(12, {5: 10}, level=100)  # 90% down at 5 now wins
    assert d.ensemble(np.zeros(12), 1) == (5, 1)
    with_curves(monkeypatch, dict.fromkeys(d.PAIRS, [0] * 12))
    assert d.ensemble(np.zeros(12), 1) is None
    with_curves(monkeypatch, dict.fromkeys(d.PAIRS, curve(2, {})))
    assert d.ensemble(np.zeros(2), 1) is None


def test_the_ensemble_divides_by_the_mean_of_the_two_middle_values(monkeypatch) -> None:
    """Window 1 on six points: four windows count, an even number.

    The first curve's counting values 2, 4, 8, 8 have median 6; the second's are 10, 7, 10, 10.
    Window 1 scores 2/6 + 10/10 and window 2 scores 4/6 + 7/10, so window 1 is lower. With
    the upper middle value, 8, as the median it would be window 2: 4/8 + 7/10 against 2/8 + 1.
    """
    curves = dict.fromkeys(d.PAIRS, [0] * 6)  # median 0: left out
    curves[(4, 4)] = [9, 2, 4, 8, 8, 9]
    curves[(8, 8)] = [9, 10, 7, 10, 10, 9]
    with_curves(monkeypatch, curves)
    assert d.ensemble(np.zeros(6), 1) == (1, 1)


def test_the_ensemble_gives_an_exact_tie_to_the_first_window(monkeypatch) -> None:
    """At 4 the divided curves are 0.2 four times and 0.4; at 7, 0.4 and 0.2 four times.

    The exact means are equal; added in order as floats they differ in the last bit.
    """
    curves = {pair: curve(12, {4: 1, 7: 1}, level=5) for pair in d.PAIRS}
    curves[d.PAIRS[-1]] = curve(12, {4: 2, 7: 1}, level=5)
    curves[d.PAIRS[0]] = curve(12, {4: 1, 7: 2}, level=5)
    with_curves(monkeypatch, curves)
    assert d.ensemble(np.zeros(12), 1) == (4, 1)


@pytest.mark.parametrize(
    ("low", "answer"),
    [
        pytest.param({4: 6, 14: 5}, (14, 1), id="the test region goes below the prefix"),
        pytest.param({4: 5, 14: 5}, None, id="equal is not below"),
        pytest.param({4: 4, 14: 5}, None, id="the prefix is lower"),
        pytest.param({10: 1, 14: 5}, (10, 1), id="the first window of the test region counts"),
        pytest.param({9: 1, 14: 5}, None, id="the last window of the prefix sets the threshold"),
        pytest.param({0: 0, 14: 5}, (14, 1), id="the first window of the series does not count"),
        pytest.param({4: 6, 19: 0}, None, id="nor does the last"),
    ],
)
def test_the_valley_answers_only_below_the_lowest_window_of_the_prefix(
    monkeypatch, low, answer
) -> None:
    with_curves(monkeypatch, {(4, 4): curve(20, low)})
    assert d.valley(np.zeros(20), 10, 1) == answer


def test_the_valley_has_no_answer_without_a_window_in_the_prefix_or_in_the_test_region(
    monkeypatch,
) -> None:
    with_curves(monkeypatch, {(4, 4): curve(20, {14: 0})})
    assert d.valley(np.zeros(20), 1, 1) is None  # the prefix holds only the first window
    assert d.valley(np.zeros(20), 19, 1) is None  # the test region holds only the last
    assert d.valley(np.zeros(20), 0, 2) is None  # no prefix: nothing sets the threshold
    with_curves(monkeypatch, {(4, 4): curve(20, {2: 0, 14: 5})})
    assert d.valley(np.zeros(20), 2, 4) is None  # a prefix shorter than the window


# --- the three rules against the protocol's words, written out with plain loops --------------


def mean_at(values, s: int, w: int) -> Fraction:
    return Fraction(sum(int(v) for v in values[s : s + w]), w)


def by_the_protocol(curves: dict, n: int, train_end: int, w: int) -> dict:
    """The answers of PROTOCOL.md for curves of length ``n``, in exact arithmetic.

    A window [s, s + w) counts if s >= w and s + w <= n - w. Density: the lowest mean, the
    first on a tie. Ensemble: each curve's means divided by their median over the windows that
    count, a median of 0 left out, then the lowest mean of those. Valley: the lowest window
    inside the test region if it is below the lowest inside the prefix.
    """
    counting = range(w, n - 2 * w + 1)

    def lowest(score, starts):
        return min(starts, key=lambda s: (score(s), s), default=None)

    main = curves[(4, 4)]
    answers = {"density": lowest(lambda s: mean_at(main, s, w), counting)}
    divided = []
    for pair in d.PAIRS:
        mid = median([mean_at(curves[pair], s, w) for s in counting]) if counting else 0
        if mid > 0:
            divided.append([mean_at(curves[pair], s, w) / mid for s in range(n - w + 1)])
    answers["ensemble"] = (
        lowest(lambda s: sum(c[s] for c in divided) / len(divided), counting) if divided else None
    )
    normal = lowest(lambda s: mean_at(main, s, w), range(w, train_end - w + 1))
    found = lowest(lambda s: mean_at(main, s, w), range(max(train_end, w), n - 2 * w + 1))
    below = (
        normal is not None
        and found is not None
        and mean_at(main, found, w) < mean_at(main, normal, w)
    )
    answers["valley"] = found if below else None
    return answers


@pytest.mark.parametrize("seed", range(40))
def test_the_rules_agree_with_the_protocol_written_out_in_loops(monkeypatch, seed: int) -> None:
    rng = np.random.default_rng(seed)
    w = int(rng.integers(1, 6))
    n = int(rng.integers(1, 9 * w + 3))
    train_end = int(rng.integers(0, n + 1))
    # few distinct values, so that ties and equal medians occur; a curve may be all zero
    curves = {pair: rng.integers(0, 4, n) * int(rng.integers(0, 3)) for pair in d.PAIRS}
    with_curves(monkeypatch, curves)
    expected = by_the_protocol(curves, n, train_end, w)
    x = np.zeros(n)
    answers = {
        "density": d.density(x, w),
        "ensemble": d.ensemble(x, w),
        "valley": d.valley(x, train_end, w),
    }
    for rule, answer in answers.items():
        assert answer is None or answer[1] == w, rule
        assert (None if answer is None else answer[0]) == expected[rule], rule


def test_the_pairs_of_the_ensemble_are_those_of_the_protocol() -> None:
    assert d.PAIRS == ((3, 3), (4, 4), (6, 4), (4, 6), (8, 8))


def test_each_method_asks_for_the_curve_the_protocol_names(monkeypatch) -> None:
    asked = []

    def recording(series, win, paa=4, alphabet=4):
        asked.append((len(series), float(series[0]), win, paa, alphabet))
        return np.zeros(len(series), dtype=int)

    monkeypatch.setattr(d, "rule_density", recording)
    methods = d.methods(np.arange(2000.0), 700, 37)
    test_region, whole = (1300, 700.0), (2000, 0.0)
    expected = {
        "density, period": [(*test_region, 37, 4, 4)],
        "density, 100": [(*test_region, 100, 4, 4)],
        "density 8x8, period": [(*test_region, 37, 8, 8)],
        "density ensemble, period": [
            (*test_region, 37, paa, alphabet) for paa, alphabet in d.PAIRS
        ],
        "density valley, period": [(*whole, 37, 4, 4)],
    }
    assert list(methods) == list(expected)
    for label, (call, offset) in methods.items():
        asked.clear()
        call()
        assert asked == expected[label], label
        assert offset == (0 if label == "density valley, period" else 700), label


def test_the_valley_is_given_the_end_of_the_prefix(monkeypatch) -> None:
    """The dip at 4 is the answer while it lies in the test region, the threshold once it
    lies in the prefix; the lowest window after it, at 14, is not below that threshold."""
    with_curves(monkeypatch, {(4, 4): curve(20, {4: 3, 14: 5})})
    answers = {
        train_end: d.methods(np.zeros(20), train_end, 1)["density valley, period"][0]()
        for train_end in (4, 5, 10)
    }
    assert answers == {4: (4, 1), 5: None, 10: None}


def test_the_five_methods_on_the_bundled_sample() -> None:
    """ecg0606 with its first 300 points as the prefix, window 60: the real curve, end to end.

    The positions were computed once with this code and once with the loop version above
    (2026-12-20); they differ from one another, so one method cannot pass for another.
    """
    x = np.genfromtxt(ecg0606_path(), delimiter=",")
    answers = {label: (call(), offset) for label, (call, offset) in d.methods(x, 300, 60).items()}
    assert answers == {
        "density, period": ((164, 60), 300),
        "density, 100": ((103, 100), 300),
        "density 8x8, period": ((140, 60), 300),
        "density ensemble, period": ((141, 60), 300),
        "density valley, period": ((469, 60), 0),
    }


def planted(n: int = 1500, at: int = 1000) -> np.ndarray:
    """A sine with one flattened cycle."""
    x = np.sin(2 * np.pi * np.arange(n) / 50) + 0.01 * np.random.default_rng(1).standard_normal(n)
    x[at : at + 50] = 0.0
    return x


def test_the_methods_find_a_planted_anomaly() -> None:
    x = planted()
    methods = d.methods(x, 500, 50)
    assert list(methods) == [
        "density, period",
        "density, 100",
        "density 8x8, period",
        "density ensemble, period",
        "density valley, period",
    ]
    for label, (call, offset) in methods.items():
        start, length = call()
        centre = offset + start + length // 2
        assert u.correct(centre, 1000, 1049), label
        assert offset == (0 if "valley" in label else 500)


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    for sid, n in ((7, 1500), (3, 1700), (9, 1300)):
        name = f"{sid:03d}_UCR_Anomaly_sine{sid}_500_1000_1049.txt"
        (data / name).write_text("\n".join(f"{v:.6f}" for v in planted(n)) + "\n")
    return data


@needs_alarm
def test_run_appends_a_row_a_series_shortest_first_and_resumes(archive, tmp_path, capsys) -> None:
    out = tmp_path / "out.jsonl"
    d.main(["run", "--data", str(archive), "--out", str(out), "--limit", "1"])
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == [9]
    d.main(["run", "--data", str(archive), "--out", str(out), "--limit", "1"])
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == [9, 7]
    d.main(["run", "--data", str(archive), "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [row["id"] for row in rows] == [9, 7, 3]  # shortest test region first, not by id
    two = tmp_path / "two.jsonl"
    d.main(["run", "--data", str(archive), "--out", str(two), "--processes", "2"])
    in_two = [json.loads(line) for line in two.read_text().splitlines()]
    assert [(r["id"], [x["p"] for x in r["results"].values()]) for r in in_two] == [
        (r["id"], [x["p"] for x in r["results"].values()]) for r in rows
    ]
    assert in_two[0]["env"]["processes"] == 2
    assert capsys.readouterr().out.count(" Y Y Y Y Y ") == 6
    row = rows[1]
    assert (row["n"], row["train_end"], row["begin"], row["end"], row["window"]) == (
        1500,
        500,
        1000,
        1049,
        50,
    )
    assert list(row["results"]) == list(d.methods(np.zeros(1), 0, 1))
    for result in row["results"].values():
        assert result["status"] == "ok" and result["correct"] is True
        assert result["p"] == result["start"] + result["length"] // 2
    assert row["env"]["processes"] == 1 and row["env"]["time_limit"] == u.TIME_LIMIT
    d.main(["run", "--data", str(archive), "--out", str(out)])
    assert len(out.read_text().splitlines()) == 3


@needs_alarm
def test_a_method_without_an_answer_is_recorded_as_such_and_is_wrong(
    archive, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(d, "valley", lambda x, train_end, win: None)
    out = tmp_path / "out.jsonl"
    d.main(["run", "--data", str(archive), "--out", str(out), "--limit", "1"])
    result = json.loads(out.read_text())["results"]["density valley, period"]
    assert (result["status"], result["correct"], result["p"]) == ("no answer", False, None)


@needs_alarm
def test_one_series_takes_the_window_from_the_prefix_and_keeps_each_status(
    archive, monkeypatch
) -> None:
    seen = []
    monkeypatch.setattr(u, "period", lambda train: seen.append(len(train)) or 50)
    monkeypatch.setattr(u, "TIME_LIMIT", 1)
    calls = {
        "an answer": (lambda: (990, 50), 0),
        "an answer in the test region": (lambda: (490, 50), 500),
        "none": (lambda: None, 0),
        "an error": (lambda: 1 / 0, 0),
        "too slow": (lambda: time.sleep(5), 0),
    }
    handed = []
    monkeypatch.setattr(
        d, "methods", lambda x, train_end, w: handed.append((len(x), train_end, w)) or calls
    )
    row = d.one_series(next(item for item in u.series(archive) if item[0] == 7))
    assert seen == [500] and handed == [(1500, 500, 50)]
    assert (row["id"], row["name"], row["n"], row["window"]) == (7, "sine7", 1500, 50)
    got = {label: (r["status"], r["p"], r["correct"]) for label, r in row["results"].items()}
    assert got == {
        "an answer": ("ok", 1015, True),
        "an answer in the test region": ("ok", 1015, True),
        "none": ("no answer", None, False),
        "an error": ("ZeroDivisionError: division by zero", None, False),
        "too slow": ("not finished", None, False),
    }
    assert 1.0 <= row["results"]["too slow"]["seconds"] < 2.0


def test_the_default_files_are_those_the_docstring_names() -> None:
    assert d.OUT == "ucr-anomaly-density.jsonl"
    assert d.PUBLISHED == "benchmarks/results/ucr-anomaly/results-rzking.jsonl"
    assert (Path(__file__).resolve().parent.parent / d.PUBLISHED).is_file()
    assert d.ONE_LINERS == ("argmax |diff|", "argmax movstd(diff, 20)", "argmin movstd(x, 20)")


def result(correct: bool, status: str = "ok", seconds: float = 1.0) -> dict:
    return {"correct": correct, "status": status, "seconds": seconds}


def test_report_counts_right_answers_by_method_bin_and_rival(tmp_path, capsys) -> None:
    env = {"cpu": "a CPU", "saxpy": "2.4.0", "git": "5daa5a8", "processes": 2, "time_limit": 600}
    labels = ["density, period", "density, 100", "density valley, period"]
    mine = [  # id, test-region length, right by label, status of the valley
        (1, 1_000, (True, False, True), "ok"),
        (2, 50_000, (True, False, False), "no answer"),
        (3, 90_000, (False, True, False), "not finished"),
        (4, 2_000, (True, True, False), "MemoryError: "),
        (5, 3_000, (False, False, False), "ok"),
    ]
    rows = [
        {
            "id": sid,
            "n": test + 100,
            "train_end": 100,
            "env": env,
            "results": {
                labels[0]: result(right[0], seconds=sid),
                labels[1]: result(right[1]),
                labels[2]: result(right[2], status, 10.0 * sid),
            },
        }
        for sid, test, right, status in mine
    ]
    rows.append(rows[0])  # a row written twice counts once
    theirs = {  # a one-liner; RRA and HOT-SAX at the period window; RRA and HOT-SAX at 100
        1: (True, True, False, False, False),
        2: (False, False, True, True, True),
        3: (False, True, True, True, False),
        4: (False, False, False, False, True),
    }  # series 5 is not in the published file
    names = (d.ONE_LINERS[0], *d.RIVALS["period"], *d.RIVALS["100"])
    published = [
        {
            "id": sid,
            "results": {name: result(right) for name, right in zip(names, flags, strict=True)}
            | {d.ONE_LINERS[1]: result(False), d.ONE_LINERS[2]: result(False)},
        }
        for sid, flags in theirs.items()
    ]
    (tmp_path / "mine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "theirs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in published))
    d.main(
        [
            "report",
            "--results",
            str(tmp_path / "mine.jsonl"),
            "--published",
            str(tmp_path / "theirs.jsonl"),
        ]
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        "5 of 250 series; a CPU, saxpy 2.4.0 (5daa5a8), 2 processes at once, 600 s a call",
        "",
        "| Method | Right, of 5 | Not finished | No answer | Failed with an error "
        "| Right on the 3 series no one-liner gets right | Seconds a series: median | largest | total |",
    ]
    assert lines[4:7] == [
        "| density, period | 3 (60%) | 0 | 0 | 0 | 2 (67%) | 3.0 | 5.0 | 15 |",
        "| density, 100 | 2 (40%) | 0 | 0 | 0 | 2 (67%) | 1.0 | 1.0 | 5 |",
        "| density valley, period | 1 (20%) | 1 | 1 | 1 | 0 (0%) | 30.0 | 50.0 | 150 |",
    ]
    assert (
        lines[8]
        == "| Method | Test region < 40,000 points (3) | ≥ 40,000 (2) | Of these, ≥ 80,000 (1) |"
    )
    assert lines[10:13] == [
        "| density, period | 2 (67%) | 1 (50%) | 0 (0%) |",
        "| density, 100 | 1 (33%) | 1 (50%) | 1 (100%) |",
        "| density valley, period | 1 (33%) | 0 (0%) | 0 (0%) |",
    ]
    assert (
        lines[14]
        == "| Method | Against | Both right | Only the density method | Only the other | Neither |"
    )
    assert lines[16:22] == [
        "| density, period | RRA none, period | 1 | 2 | 1 | 0 |",
        "| density, period | HOT-SAX, period | 1 | 2 | 1 | 0 |",
        "| density, 100 | RRA none, 100 | 1 | 1 | 1 | 1 |",
        "| density, 100 | HOT-SAX, 100 | 1 | 1 | 1 | 1 |",
        "| density valley, period | RRA none, period | 1 | 0 | 1 | 2 |",
        "| density valley, period | HOT-SAX, period | 0 | 1 | 2 | 1 |",
    ]
    assert lines[23] == (
        f"The other methods' answers are those of {tmp_path / 'theirs.jsonl'}, the published main"
        " run: reruns are not applied, so its counts can differ from the README's table."
        " 4 of the 5 series are in that file."
    )


def test_report_refuses_a_results_file_without_rows(tmp_path) -> None:
    (tmp_path / "none.jsonl").write_text("")
    with pytest.raises(SystemExit, match="none.jsonl holds no rows"):
        d.main(["report", "--results", str(tmp_path / "none.jsonl")])
