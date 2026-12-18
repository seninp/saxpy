"""The report of benchmarks/ucr_anomaly.py: the scoring rule, which reruns count, and how the
block labels them."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import ucr_anomaly as u  # noqa: E402

MAIN = {"date": "2026-12-15", "cpu": "AMD Ryzen", "python": "3.12", "numpy": "2.3.5"}
MAIN |= {"saxpy": "2.2.0", "git": "abc", "time_limit": 600, "processes": 12}
CLOUD = {"cpu": "Intel Xeon", "python": "3.12", "numpy": "2.3.5", "saxpy": "2.3.0"}
CLOUD |= {"aeon": "1.6.0", "time_limit": 1200, "time_limit_basis": "600 s x 2 / 1"}
LATE = {"p": None, "start": None, "length": None, "status": "not finished", "seconds": 600.0}
LATE |= {"correct": False}
RIGHT = 1505  # an answer the label of every series accepts; 9 is wrong
CLOUD_LINE = (
    "- Rerun alone on a second machine, the Intel Xeon (aeon 1.6.0, saxpy 2.3.0, Python 3.12, "
    "NumPy 2.3.5), at 1200 s: 1 call that did not finish; 1 finished, 1 right. The limit came "
    "from an earlier timing, recorded as “600 s x 2 / 1”; that timing is not in the input files."
)


def answer(p, seconds=1.0):
    res = {"p": p, "start": p, "length": 1, "status": "ok", "seconds": seconds}
    return res | {"correct": p == RIGHT}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def edit(path, f):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    write(Path(path), [f(r) for r in rows])


@pytest.fixture
def main(tmp_path):
    """Series 1 and 2 with a test region of 1,000 points, series 3 of 99,000; MERLIN is right
    on series 1 and did not finish on 2 and 3 on the main machine."""
    saxpy, aeon = [], []
    for sid, n in ((1, 2000), (2, 2000), (3, 100_000)):
        row = {"id": sid, "name": "s", "n": n, "train_end": 1000, "begin": 1500, "end": 1510}
        row["window"] = 50
        saxpy.append(row | {"results": {"RRA none, period": answer(RIGHT)}, "env": MAIN})
        merlin = answer(RIGHT) if sid == 1 else LATE
        aeon.append(row | {"results": {"MERLIN": merlin}, "env": MAIN | {"aeon": "1.6.0"}})
    return [write(tmp_path / "saxpy.jsonl", saxpy), write(tmp_path / "aeon.jsonl", aeon)]


def row(p, sid=2, env=None, limit=None, seconds=1.0, method="MERLIN", first=LATE, res=None, **x):
    """A rerun row of method on series sid, answer p."""
    res = res or answer(p, seconds) | ({"time_limit": limit} if limit else {})
    again = {"id": sid, "method": method, "first": first, "rerun": res}
    return again | ({"env": env} if env else {}) | x


def rerun(path, p, env=None, limit=None, **kwargs):
    """A rerun file with one row."""
    return write(path, [row(p, env=env, limit=limit, **kwargs)])


def report(paths, checks=(), supplied=None):
    """MERLIN's right answers, and the block's lines."""
    rows, envs, counted, again, chk, pending = u.load(paths, list(checks), supplied or {})
    text = u.block(rows, envs, counted, again, chk, pending, "report")
    return sum(r["results"]["MERLIN"]["correct"] for r in rows), text.splitlines()


# ---- the scoring rule ----


@pytest.mark.parametrize(
    ("p", "begin", "end", "ok"),
    [
        (1400, 1500, 1510, False),  # L = 11 < 100: from begin - 100 to end + 100, exclusive
        (1401, 1500, 1510, True),
        (1609, 1500, 1510, True),
        (1610, 1500, 1510, False),
        (800, 1000, 1199, False),  # L = 200 > 100: from begin - L to end + L, exclusive
        (801, 1000, 1199, True),
        (1398, 1000, 1199, True),
        (1399, 1000, 1199, False),
    ],
)
def test_scoring_rule(p, begin, end, ok):
    assert u.correct(p, begin, end) is ok


@pytest.mark.parametrize(
    ("found", "p", "ok"),
    [
        ((390, 20), 1400, False),
        ((391, 20), 1401, True),
        ((608, 3), 1609, True),
        (None, None, False),
    ],
)
def test_result_scores_the_centre_of_the_answer_in_the_whole_series(found, p, ok):
    status = "ok" if found else "not finished"
    res = u.result(found, status, 1.0, 1000, 1500, 1510)
    assert (res["p"], res["correct"], res["status"]) == (p, ok, status)
    assert res["start"] == (None if found is None else found[0] + 1000)
    assert res["length"] == (None if found is None else found[1])


# ---- the tables ----


def test_main_table(main, tmp_path):
    right, lines = report([*main, rerun(tmp_path / "cloud.jsonl", RIGHT, CLOUD, 1200)])
    assert right == 2
    assert (
        "| Method | Right, of 3 | Not finished | IoU where right, median "
        "| Length ÷ anomaly length, median |"
    ) in lines
    assert "| MERLIN | 2 (67%) | 1 | 0.09 | 0.09 |" in lines
    assert not any("Seconds" in line for line in lines)


def test_upper_median_and_iou(main, tmp_path):
    res = answer(RIGHT) | {"start": 1499, "length": 12}  # 1499..1510; the label is 1500..1510
    lines = report([*main, write(tmp_path / "solo.jsonl", [row(RIGHT, res=res)])])[1]
    assert "| MERLIN | 2 (67%) | 1 | 0.92 | 1.09 |" in lines


def test_test_region_table(main):
    lines = report(main)[1]
    assert (
        "| Method | Test region < 40,000 points (2) | ≥ 40,000 (1) | Of these, ≥ 80,000 (1) |"
    ) in lines
    assert "| RRA none, period | 2 (100%) | 1 (100%) | 1 (100%) |" in lines
    assert "| MERLIN | 1 (50%) | 0 (0%) | 0 (0%) |" in lines


def test_test_region_bin_edges(tmp_path):
    rows = [
        {"id": i, "name": "s", "n": 1000 + t, "train_end": 1000, "begin": 1500, "end": 1510}
        | {"window": 50, "results": {"RRA none, period": answer(RIGHT)}, "env": MAIN}
        for i, t in enumerate((39_999, 40_000, 79_999, 80_000), 1)
    ]
    rows, envs, *rest = u.load([write(tmp_path / "saxpy.jsonl", rows)], [], {})
    lines = u.block(rows, envs, *rest, "report").splitlines()
    assert (
        "| Method | Test region < 40,000 points (1) | ≥ 40,000 (3) | Of these, ≥ 80,000 (1) |"
        in (lines)
    )


def test_one_liner_column(main):
    def add(r):
        r["results"]["argmax |diff|"] = answer(RIGHT if r["id"] == 1 else 9)
        r["results"]["argmin movstd(x, 20)"] = answer(RIGHT if r["id"] == 2 else 9)
        return r

    edit(main[0], add)
    lines = report(main)[1]
    assert lines[2].endswith(" Right on the 1 series no one-liner gets right |")
    assert "| RRA none, period | 3 (100%) | 0 | 0.09 | 0.09 | 1 (100%) |" in lines
    assert "| `argmax(abs(diff(x)))` | 1 (33%) | 0 | – | – | – |" in lines
    assert "| MERLIN | 1 (33%) | 2 | 0.09 | 0.09 | 0 (0%) |" in lines
    assert "- A one-line detector is right on 2 of the 3 series." in lines


def test_skipped_is_wrong_not_unfinished(main):
    skipped = LATE | {"status": "skipped", "seconds": 0.0}

    def add(r):
        r["results"]["HOT-SAX, period"] = skipped if r["id"] == 2 else answer(9)
        return r

    edit(main[0], add)
    lines = report(main)[1]
    assert "| HOT-SAX, period | 0 (0%) | 0 | – | – |" in lines
    assert (
        "- HOT-SAX, period: skipped 1 series, where its table of z-normalized windows would "
        "exceed 1 GiB; these count as wrong."
    ) in lines


def test_stamp_line(main):
    first = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", "STAMP", report(main)[1][0])
    assert first == (
        "_Generated STAMP by `uv run report`. RRA, HOT-SAX and the one-liners ran on 2026-12-15, "
        "AMD Ryzen, with saxpy 2.2.0 (abc), Python 3.12, NumPy 2.3.5; MERLIN and MADRID ran on "
        "2026-12-15, AMD Ryzen, with aeon 1.6.0 and saxpy 2.2.0 (abc), Python 3.12, NumPy 2.3.5. "
        "Interim: 2 calls not finished under load and not yet rerun alone._"
    )


@pytest.mark.parametrize("processes", [{"processes": 1}, {}])
def test_main_run_alone(main, processes):
    for path in main:
        edit(path, lambda r: r | {"env": {k: v for k, v in r["env"].items() if k != "processes"}})
        edit(path, lambda r: r | {"env": r["env"] | processes})
    lines = report(main)[1]
    assert lines[0].endswith("Interim: 2 calls not finished and not yet rerun alone._")
    assert "- Time limit: 600 s a call on the main run's machine, the AMD Ryzen." in lines


def test_only_common_series_count(main):
    assert "- Only the 3 series every result file has are counted." in report(main)[1]
    head = "".join(Path(main[1]).read_text(encoding="utf-8").splitlines(True)[:2])
    Path(main[1]).write_text(head, encoding="utf-8")
    assert "- Only the 2 series every result file has are counted." in report(main)[1]


# ---- environments ----


def test_rerun_elsewhere_counts_with_its_environment(main, tmp_path):
    right, lines = report([*main, rerun(tmp_path / "cloud.jsonl", RIGHT, CLOUD, 1200)])
    assert right == 2
    assert (
        "- Time limit: 600 s a call on the main run's machine, the AMD Ryzen, with 12 processes "
        "at once."
    ) in lines
    assert CLOUD_LINE in lines


def masked(result):
    right, lines = result
    return right, [re.sub(r"\d\d:\d\d UTC", "HH:MM UTC", line) for line in lines]


def test_both_env_forms(main, tmp_path):
    expected = masked(report([*main, rerun(tmp_path / "cloud.jsonl", RIGHT, CLOUD, 1200)]))
    bare = rerun(tmp_path / "bare.jsonl", RIGHT, limit=1200)
    names = ["saxpy.jsonl", "aeon.jsonl", "bare.jsonl"]
    one = write(tmp_path / "env.jsonl", [CLOUD])
    supplied = u.read_envs([f"bare.jsonl={one}"], names)
    assert masked(report([*main, bare], supplied=supplied)) == expected
    mapping = tmp_path / "envs.json"
    mapping.write_text(json.dumps({"bare.jsonl": CLOUD}), encoding="utf-8")
    supplied = u.read_envs([str(mapping)], names)
    assert masked(report([*main, bare], supplied=supplied)) == expected


def test_main_rows_need_an_environment(main):
    edit(main[0], lambda r: {k: v for k, v in r.items() if k != "env"})
    with pytest.raises(SystemExit, match="carry no environment"):
        report(main)
    assert report(main, supplied={"saxpy.jsonl": MAIN})[0] == 1


@pytest.mark.parametrize(
    ("specs", "match"),
    [
        (["other.jsonl={env}"], "no input file is named other.jsonl"),
        (["bare.jsonl={env}", "bare.jsonl={env}"], "given twice"),
        (["bare.jsonl={env}", "{mapping}"], "given twice"),
    ],
)
def test_env_names_must_match_inputs_once(tmp_path, specs, match):
    env = write(tmp_path / "env.jsonl", [CLOUD])
    mapping = tmp_path / "envs.json"
    mapping.write_text(json.dumps({"bare.jsonl": CLOUD}), encoding="utf-8")
    specs = [s.format(env=env, mapping=mapping) for s in specs]
    with pytest.raises(SystemExit, match=match):
        u.read_envs(specs, ["bare.jsonl"])


def test_inputs_with_one_name_are_refused(main, tmp_path):
    (tmp_path / "b").mkdir()
    twin = rerun(tmp_path / "b" / "aeon.jsonl", RIGHT)
    args = argparse.Namespace(files=[*main, twin], check=[], env=[], update_readme=False)
    args.published = False
    with pytest.raises(SystemExit, match="two input files are named aeon.jsonl"):
        u.report(args)


def test_two_main_environments(main, tmp_path):
    edit(main[1], lambda r: r | ({"env": r["env"] | {"aeon": "1.5.0"}} if r["id"] == 3 else {}))
    assert report([*main, rerun(tmp_path / "cloud.jsonl", RIGHT, CLOUD, 1200)])[0] == 2
    with pytest.raises(SystemExit, match="give its environment"):
        report([*main, rerun(tmp_path / "solo.jsonl", RIGHT)])


# ---- which reruns count ----


def test_rerun_at_another_limit_without_environment_is_refused(main, tmp_path):
    with pytest.raises(SystemExit, match="ran at 1200 s, the main run at 600 s; give its"):
        report([*main, rerun(tmp_path / "cloud.jsonl", RIGHT, limit=1200)])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"env": CLOUD, "method": "MADRID"}, "no such call"),
        ({"env": CLOUD, "window": 51}, "not of this run's call"),
        ({"env": CLOUD, "first": answer(1)}, "not of this run's call"),
        ({"env": CLOUD | {"aeon": "1.5.0"}}, "ran aeon 1.5.0"),
        ({"env": {k: v for k, v in CLOUD.items() if k != "cpu"}}, "lacks cpu"),
        ({"env": {k: v for k, v in CLOUD.items() if k != "time_limit"}}, "lacks time_limit"),
        ({"env": {k: v for k, v in CLOUD.items() if k != "aeon"}}, "lacks aeon"),
        ({"env": CLOUD | {"time_limit": 900}, "limit": 1200}, "records a 1200 s limit, its envi"),
        (
            {
                "env": MAIN | {"saxpy": "2.1.0"},
                "method": "RRA none, period",
                "first": answer(RIGHT),
            },
            "ran saxpy 2.1.0",
        ),
    ],
)
def test_rerun_that_cannot_count_is_refused(main, tmp_path, kwargs, match):
    with pytest.raises(SystemExit, match=match):
        report([*main, rerun(tmp_path / "r.jsonl", RIGHT, **kwargs)])


def test_a_call_twice_in_one_file_is_refused(main, tmp_path):
    path = rerun(tmp_path / "solo.jsonl", RIGHT)
    Path(path).write_text(Path(path).read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(SystemExit, match="twice"):
        report([*main, path])
    Path(main[1]).write_text(Path(main[1]).read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(SystemExit, match="twice"):
        report(main)


def test_two_methods_of_one_series_in_one_file(main, tmp_path):
    both = [row(RIGHT), row(RIGHT, method="RRA none, period", first=answer(RIGHT))]
    assert report([*main, write(tmp_path / "solo.jsonl", both)])[0] == 2


def test_rerun_of_a_series_not_counted_is_ignored(main, tmp_path):
    assert report([*main, rerun(tmp_path / "solo.jsonl", RIGHT, sid=4)])[0] == 1


@pytest.mark.parametrize("cloud_first", [True, False])
def test_rerun_on_the_main_machine_counts_over_one_elsewhere(main, tmp_path, cloud_first):
    solo = rerun(tmp_path / "solo.jsonl", 9)  # wrong; no environment: the main run's machine
    cloud = rerun(tmp_path / "cloud.jsonl", RIGHT, CLOUD, 1200)
    right, lines = report([*main, *([cloud, solo] if cloud_first else [solo, cloud])])
    assert right == 1
    assert (
        "- Rerun alone on the main run's machine at 600 s: 1 call that did not finish; "
        "1 finished, 0 right."
    ) in lines
    assert (
        "- Of two reruns of one call, the one on the main run's machine counts, else the one in "
        "the later file; not counted: 2:MERLIN."
    ) in lines


def test_of_two_reruns_elsewhere_the_later_file_counts(main, tmp_path):
    first = rerun(tmp_path / "one.jsonl", 9, CLOUD, 1200)
    later = rerun(tmp_path / "two.jsonl", RIGHT, CLOUD | {"cpu": "Other"}, 1200)
    assert report([*main, first, later])[0] == 2
    assert report([*main, later, first])[0] == 1


def test_of_two_reruns_on_the_main_machine_the_later_file_counts(main, tmp_path):
    one, two = rerun(tmp_path / "one.jsonl", 9), rerun(tmp_path / "two.jsonl", RIGHT)
    assert report([*main, one, two])[0] == 2
    assert report([*main, two, one])[0] == 1


def test_reruns_not_counted_are_listed_by_id(main, tmp_path):
    one = write(tmp_path / "one.jsonl", [row(9, 3), row(9, 2)])
    two = write(tmp_path / "two.jsonl", [row(RIGHT, 3), row(RIGHT, 2)])
    assert report([*main, one, two])[1][-1].endswith("not counted: 2:MERLIN, 3:MERLIN.")


# ---- the rerun lines ----


def test_processes_set_a_rerun_apart(main, tmp_path):
    loaded = rerun(tmp_path / "loaded.jsonl", RIGHT, MAIN | {"aeon": "1.6.0"}, 600)
    solo = rerun(tmp_path / "solo.jsonl", RIGHT, sid=3)
    lines = report([*main, loaded, solo])[1]
    assert any(x.startswith("- Rerun with 12 processes at once on the main run's") for x in lines)
    assert any(x.startswith("- Rerun alone on the main run's machine") for x in lines)


@pytest.mark.parametrize(
    ("change", "where"),
    [
        (
            {"time_limit": 1200},
            "the main run's machine (aeon 1.6.0, saxpy 2.2.0, Python 3.12, NumPy 2.3.5) at 1200",
        ),
        (
            {"cpu": "Other"},
            "a second machine, the Other (aeon 1.6.0, saxpy 2.2.0, Python 3.12, NumPy 2.3.5), "
            "at 600",
        ),
    ],
)
def test_main_machine_needs_its_cpu_and_limit(main, tmp_path, change, where):
    env = MAIN | {"aeon": "1.6.0", "processes": 1} | change
    lines = report([*main, rerun(tmp_path / "r.jsonl", RIGHT, env, env["time_limit"])])[1]
    assert lines[-1].startswith(f"- Rerun alone on {where} s: 1 call")


def test_two_limits_elsewhere_two_lines(main, tmp_path):
    a = rerun(tmp_path / "a.jsonl", RIGHT, CLOUD, 1200)
    b = rerun(tmp_path / "b.jsonl", RIGHT, CLOUD | {"time_limit": 900}, 900, sid=3)
    lines = report([*main, a, b])[1]
    assert (
        sum(line.startswith("- Rerun alone on a second machine, the Intel Xeon") for line in lines)
        == 2
    )


def test_rerun_line_of_mixed_firsts_and_a_failure(main, tmp_path):
    fail = LATE | {"status": "ValueError: x"}
    rows = [row(None, 2, res=fail), row(RIGHT, 1, first=answer(RIGHT))]
    lines = report([*main, write(tmp_path / "solo.jsonl", rows)])[1]
    assert "- Rerun alone on the main run's machine at 600 s: 2 calls; 1 finished, 1 right." in (
        lines
    )


# ---- check reruns ----


def test_check_reruns_are_compared_never_counted(main, tmp_path):
    solo = rerun(tmp_path / "solo.jsonl", RIGHT, seconds=100.0)
    later = CLOUD | {"utc": "2026-12-17"}  # the same machine and limit, another run
    cloud = rerun(tmp_path / "cloud.jsonl", RIGHT, later, 1200, seconds=950.0, sid=3)
    calib = rerun(tmp_path / "calib.jsonl", 9, CLOUD, 1200, seconds=150.0)  # wrong
    right, lines = report([*main, solo, cloud], [calib])
    assert right == 3
    assert lines[-1] == (
        "- Check reruns, not counted: 2:MERLIN on the second machine gave another answer than "
        "its counted rerun on the main run's machine, and took 1.50 times as long (150.0 s vs "
        "100.0 s). By this ratio the 1200 s limit on the second machine corresponds to 800 s on "
        "the main run's machine. 1 of the 1 right answer of the reruns on the second machine "
        "took longer than 900 s (600 s at the smallest ratio) and may not have finished "
        "in 600 s on the main run's machine: 3:MERLIN."
    )
    calib = rerun(tmp_path / "calib.jsonl", RIGHT, CLOUD, 1200, seconds=150.0)
    lines = report([*main, solo], [calib])[1]
    assert "gave the same answer as its counted rerun on the main run's machine, and" in lines[-1]
    assert lines[-1].endswith(" No counted rerun ran on the second machine at 1200 s.")
    with pytest.raises(SystemExit, match="no counted rerun"):
        report(main, [calib])
    with pytest.raises(SystemExit, match="not a rerun file"):
        report([main[0], solo], [main[1]])


def test_two_ratios_and_the_cut(main, tmp_path):
    solo = write(
        tmp_path / "solo.jsonl", [row(RIGHT, 2, seconds=100.0), row(RIGHT, 3, seconds=200.0)]
    )
    cloud = write(
        tmp_path / "cloud.jsonl", [row(RIGHT, 1, CLOUD, 1200, 900.0, first=answer(RIGHT))]
    )
    calib = write(
        tmp_path / "calib.jsonl",
        [row(RIGHT, 2, CLOUD, 1200, 150.0), row(RIGHT, 3, CLOUD, 1200, 400.0)],
    )
    assert report([*main, solo, cloud], [calib])[1][-1] == (
        "- Check reruns, not counted: 2:MERLIN and 3:MERLIN on the second machine gave the same "
        "answers as their counted reruns on the main run's machine, and took 1.50 and 2.00 times "
        "as long (150.0 s vs 100.0 s, 400.0 s vs 200.0 s). By these ratios the 1200 s limit on "
        "the second machine corresponds to 600 to 800 s on the main run's machine. 0 of the 1 "
        "right answer of the reruns on the second machine took longer than 900 s (600 s at the "
        "smallest ratio) and may not have finished in 600 s on the main run's machine."
    )
    cloud = write(tmp_path / "cloud.jsonl", [row(9, 1, CLOUD, 1200, 900.0, first=answer(RIGHT))])
    assert report([*main, solo, cloud], [calib])[1][-1].endswith(
        " None of the reruns on the second machine at 1200 s is right."
    )


def test_no_ratio_unless_both_finished_and_the_check_ran_elsewhere(main, tmp_path):
    solo = rerun(tmp_path / "solo.jsonl", RIGHT, seconds=100.0)
    late = LATE | {"seconds": 1200.0, "time_limit": 1200}
    calib = write(tmp_path / "calib.jsonl", [row(None, 2, CLOUD, res=late)])
    assert "times as long" not in report([*main, solo], [calib])[1][-1]
    calib = rerun(tmp_path / "calib.jsonl", RIGHT, seconds=150.0)  # on the main machine
    assert "times as long" not in report([*main, solo], [calib])[1][-1]


# ---- the README block, from the committed result files ----

ROOT = Path(__file__).resolve().parent.parent
STAMP = re.compile(r"^_Generated \d{4}-\d\d-\d\d \d\d:\d\d UTC by ")


def readme_block() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return text.split(u.START + "\n", 1)[1].split("\n" + u.END, 1)[0]


def regenerate(root, monkeypatch) -> str:
    """The block that the command printed in README.md generates from the files under root."""
    command = re.search(r"by `uv run python benchmarks/ucr_anomaly.py (.*?)`", readme_block())[1]
    written = []
    monkeypatch.setattr(u, "replace_block", lambda start, end, text: written.append(text))
    monkeypatch.chdir(root)
    u.report(u.parser().parse_args(shlex.split(command)))
    return written[0]


def same_block(a: str, b: str) -> bool:
    return STAMP.sub("_Generated STAMP by ", a) == STAMP.sub("_Generated STAMP by ", b)


def test_readme_block_regenerates_from_the_committed_files(monkeypatch, capsys):
    block, generated = readme_block(), regenerate(ROOT, monkeypatch)
    assert same_block(generated, block)
    assert not same_block(generated, block.replace("| MERLIN | 103 (41%) |", "| MERLIN | 104 |"))


CLOUD_FILE = "benchmarks/results/ucr-anomaly/cloud-2026-12-17/reruns-merlin-cloud.jsonl"


def test_the_block_changes_with_one_rerun_answer(tmp_path, monkeypatch, capsys):
    shutil.copytree(ROOT / "benchmarks" / "results", tmp_path / "benchmarks" / "results")
    moved = []

    def move(r):  # a right answer moved 50,000 points, consistently scored
        x = r["rerun"]
        if x["correct"] and not moved:
            moved.append(r["id"])
            x["start"] += 50_000
            x["p"] += 50_000
            x["correct"] = False
        return r

    edit(tmp_path / CLOUD_FILE, move)
    assert moved
    assert not same_block(regenerate(tmp_path, monkeypatch), readme_block())


def test_a_stored_score_that_is_not_the_scripts_is_refused(tmp_path, monkeypatch, capsys):
    shutil.copytree(ROOT / "benchmarks" / "results", tmp_path / "benchmarks" / "results")
    flipped = []

    def flip(r):
        if r["rerun"]["correct"] and not flipped:
            flipped.append(r["id"])
            r["rerun"]["correct"] = False
        return r

    edit(tmp_path / CLOUD_FILE, flip)
    with pytest.raises(SystemExit, match=f"rerun of {flipped[0]}:MERLIN: stored p "):
        regenerate(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x | {"correct": not x["correct"]},  # the score
        lambda x: x | {"p": x["p"] + 1},  # the centre
    ],
)
def test_stored_scores_are_rescored(main, tmp_path, change):
    bad = row(RIGHT, res=change(answer(RIGHT)))
    with pytest.raises(SystemExit, match="rerun of 2:MERLIN: stored p "):
        report([*main, write(tmp_path / "r.jsonl", [bad])])

    def spoil(r):
        return r | {"results": {"MERLIN": change(r["results"]["MERLIN"])}} if r["id"] == 1 else r

    edit(main[1], spoil)
    with pytest.raises(SystemExit, match="aeon.jsonl: 1:MERLIN: stored p "):
        report(main)


def test_published_takes_no_other_inputs(main):
    args = u.parser().parse_args(["report", "--published", main[0]])
    with pytest.raises(SystemExit, match="--published takes no files"):
        u.report(args)


def test_some_check_answers_differ(main, tmp_path):
    solo = write(tmp_path / "solo.jsonl", [row(RIGHT, 2), row(RIGHT, 3)])
    calib = write(tmp_path / "calib.jsonl", [row(9, 2, CLOUD, 1200), row(RIGHT, 3, CLOUD, 1200)])
    assert report([*main, solo], [calib])[1][-1].startswith(
        "- Check reruns, not counted: 2:MERLIN and 3:MERLIN on the second machine gave the same "
        "answers as their counted reruns on the main run's machine except on 2:MERLIN, and took "
    )


def test_the_published_files_are_not_ignored_by_git():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    paths = [*u.PUBLISHED["files"], *u.PUBLISHED["check"]]
    paths += [spec.rpartition("=")[2] for spec in u.PUBLISHED["env"]]
    for path in paths:
        ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
        assert ignored.returncode == 1, path


# ---- more check-rerun and machine cases ----

OTHER = CLOUD | {"cpu": "Other"}


def test_reruns_there_need_the_checks_limit(main, tmp_path):
    solo = write(tmp_path / "solo.jsonl", [row(RIGHT, 2, seconds=100.0)])
    at900 = CLOUD | {"time_limit": 900}
    cloud = write(tmp_path / "cloud.jsonl", [row(RIGHT, 3, at900, 900, 950.0)])
    calib = write(tmp_path / "calib.jsonl", [row(RIGHT, 2, CLOUD, 1200, 150.0)])
    line = report([*main, solo, cloud], [calib])[1][-1]
    assert line.endswith(" No counted rerun ran on the second machine at 1200 s.")


def test_no_ratio_against_a_counted_rerun_elsewhere(main, tmp_path):
    cloud = write(tmp_path / "cloud.jsonl", [row(RIGHT, 2, CLOUD, 1200, 100.0)])
    calib = write(tmp_path / "calib.jsonl", [row(RIGHT, 2, OTHER, 1200, 150.0)])
    assert "times as long" not in report([*main, cloud], [calib])[1][-1]


def test_check_scores_are_rescored(main, tmp_path):
    solo = write(tmp_path / "solo.jsonl", [row(RIGHT, 2)])
    bad = answer(RIGHT) | {"correct": False, "time_limit": 1200}
    calib = write(tmp_path / "calib.jsonl", [row(None, 2, CLOUD, res=bad)])
    with pytest.raises(SystemExit, match="rerun of 2:MERLIN: stored p 1505, correct False; "):
        report([*main, solo], [calib])


def test_every_label_of_a_main_row_is_rescored(main):
    wrong = answer(9) | {"correct": True}
    edit(main[0], lambda r: r | {"results": r["results"] | {"argmax |diff|": wrong}})
    with pytest.raises(
        SystemExit,
        match=r"saxpy.jsonl: 1:argmax \|diff\|: stored p 9, correct True; "
        "the script gives p 9, correct False",
    ):
        report(main)


@pytest.mark.parametrize("extra", [["--check", "x.jsonl"], ["--env", "x.jsonl=y.json"]])
def test_published_takes_no_check_or_env(extra):
    with pytest.raises(SystemExit, match="--published takes no files"):
        u.report(u.parser().parse_args(["report", "--published", *extra]))


def test_two_other_machines_are_named_by_cpu(main, tmp_path):
    solo = write(tmp_path / "solo.jsonl", [row(RIGHT, 2, seconds=100.0)])
    cloud = write(tmp_path / "cloud.jsonl", [row(RIGHT, 3, CLOUD, 1200)])
    calib = write(tmp_path / "calib.jsonl", [row(RIGHT, 2, OTHER, 1200, 150.0)])
    lines = report([*main, solo, cloud], [calib])[1]
    assert any(x.startswith("- Rerun alone on the Intel Xeon (aeon 1.6.0, ") for x in lines)
    assert lines[-1].startswith("- Check reruns, not counted: 2:MERLIN on the Other gave ")


def test_a_machine_with_checks_only_is_the_second_machine(main, tmp_path):
    solo = write(tmp_path / "solo.jsonl", [row(RIGHT, 2, seconds=100.0)])
    calib = write(tmp_path / "calib.jsonl", [row(RIGHT, 2, CLOUD, 1200, 150.0)])
    lines = report([*main, solo], [calib])[1]
    assert lines[-1].startswith("- Check reruns, not counted: 2:MERLIN on the second machine ")


def test_main_run_on_two_machines(main, tmp_path):
    edit(main[0], lambda r: r | {"env": r["env"] | {"cpu": "Other Ryzen"}})
    lines = report([*main, write(tmp_path / "c.jsonl", [row(RIGHT, 2, CLOUD, 1200)])])[1]
    assert (
        "- Time limit: 600 s a call on the main run's machines, the Other Ryzen and the AMD "
        "Ryzen, with 12 processes at once."
    ) in lines
    assert any(x.startswith("- Rerun alone on a second machine, the Intel Xeon") for x in lines)


def test_several_rerun_machines_are_named_by_cpu(main, tmp_path):
    calls = [(2, "MERLIN"), (3, "MERLIN"), (1, "RRA none, period")]
    paths = []
    for i, (sid, method) in enumerate(calls, 1):
        env = MAIN | {"aeon": "1.6.0", "cpu": f"C{i}", "processes": 1}
        first = LATE if method == "MERLIN" else answer(RIGHT)
        one = row(RIGHT, sid, env, 600, method=method, first=first)
        paths.append(write(tmp_path / f"r{i}.jsonl", [one]))
    lines = report([*main, *paths])[1]
    for i in (1, 2, 3):
        assert any(x.startswith(f"- Rerun alone on the C{i} (aeon 1.6.0, ") for x in lines)
    assert not any("second machine" in x for x in lines)


def test_their_counted_reruns_on_two_machines(main, tmp_path):
    solo = write(tmp_path / "solo.jsonl", [row(RIGHT, 2, seconds=100.0)])
    cloud = write(tmp_path / "cloud.jsonl", [row(RIGHT, 3, CLOUD, 1200)])
    checks = [row(RIGHT, 2, OTHER, 1200, 150.0), row(RIGHT, 3, OTHER, 1200)]
    calib = write(tmp_path / "calib.jsonl", checks)
    line = report([*main, solo, cloud], [calib])[1][-1]
    assert (
        "gave the same answers as their counted reruns, and took 1.50 times as long (2: 150.0"
    ) in line


def test_ratio_of_one_range_rounds_to_one_number(main, tmp_path):
    solos = [row(RIGHT, 2, seconds=100.0), row(RIGHT, 3, seconds=200.0)]
    solo = write(tmp_path / "solo.jsonl", solos)
    checks = [row(RIGHT, 2, CLOUD, 1200, 150.0), row(RIGHT, 3, CLOUD, 1200, 300.02)]
    calib = write(tmp_path / "calib.jsonl", checks)
    line = report([*main, solo], [calib])[1][-1]
    assert "the 1200 s limit on the second machine corresponds to 800 s on the main" in line


def test_calls_stuck_on_the_main_machine_are_named(main, tmp_path):
    solo = write(tmp_path / "solo.jsonl", [row(None, 2, res=LATE)])
    cloud = write(tmp_path / "cloud.jsonl", [row(RIGHT, 3, CLOUD, 1200)])
    lines = report([*main, solo, cloud])[1]
    assert (
        "- 2:MERLIN did not finish when rerun alone on the main run's machine at 600 s and was "
        "not rerun on the second machine, where the other MERLIN reruns had 1200 s; it counts as "
        "not finished."
    ) in lines
    assert lines.index(CLOUD_LINE) + 1 == lines.index(next(x for x in lines if "when rerun" in x))
    again = write(tmp_path / "again.jsonl", [row(RIGHT, 2, CLOUD, 1200)])
    lines = report([*main, solo, cloud, again])[1]
    assert not any("did not finish when rerun" in x for x in lines)
    assert not any("did not finish when rerun" in x for x in report([*main, solo])[1])


@pytest.mark.parametrize("encoding", ["cp1252", "latin-1"])
def test_report_writes_the_block_whatever_the_output_encoding(tmp_path, encoding):
    shutil.copytree(ROOT / "benchmarks", tmp_path / "benchmarks")
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    readme = tmp_path / "README.md"
    text = readme.read_text(encoding="utf-8")
    readme.write_text(
        text.replace("| MERLIN | 103 (41%) |", "| MERLIN | edited |"), encoding="utf-8"
    )
    env = os.environ | {"PYTHONIOENCODING": encoding, "PYTHONDONTWRITEBYTECODE": "1"}
    command = ["benchmarks/ucr_anomaly.py", "report", "--published", "--update-readme"]
    done = subprocess.run([sys.executable, *command], cwd=tmp_path, env=env, capture_output=True)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    written = readme.read_text(encoding="utf-8")
    block = written.split(u.START + "\n", 1)[1].split("\n" + u.END, 1)[0]
    assert same_block(block, readme_block())
    assert "| MERLIN | 103 (41%) |" in done.stdout.decode("utf-8")
