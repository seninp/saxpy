"""Tests of benchmarks/rule_density.py: the curve, its window means and its lowest windows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from saxpy import ecg0606_path
from saxpy.repair import str_to_repair_grammar
from saxpy.sax import sax_via_window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import rule_density as rd  # noqa: E402

ECG = np.genfromtxt(ecg0606_path(), delimiter=",")


def counted_one_by_one(series, win, paa, alphabet, nr) -> np.ndarray:
    """The curve counted one window at a time: a rule occurrence over tokens a to b covers
    every window whose token lies between a and b, the token of a window being the last one
    that starts at or before it. This states the mapping apart from rra.py and the script."""
    words = sax_via_window(series, win, paa, alphabet_size=alphabet, nr_strategy=nr)
    word_at = {p: w for w, ps in words.items() for p in ps}
    starts = sorted(word_at)
    cover = np.zeros(len(series), dtype=int)
    if not starts:
        return cover
    token_of = np.searchsorted(starts, np.arange(len(series) - win + 1), side="right") - 1
    for rule_id, rule in str_to_repair_grammar(" ".join(word_at[p] for p in starts)).items():
        if rule_id != 0:
            for first, last in rule.intervals:
                covered = np.zeros(len(series), dtype=bool)
                for p in np.flatnonzero((token_of >= first) & (token_of <= last)):
                    covered[p : p + win] = True
                cover += covered
    return cover


@pytest.mark.parametrize(
    ("win", "paa", "alphabet", "nr"),
    [(120, 6, 4, "mindist")],
)
def test_the_mindist_curve_counts_the_rule_occurrences_over_each_point(
    win, paa, alphabet, nr
) -> None:
    curve = rd.rule_density(ECG, win, paa, alphabet, nr)
    assert curve.shape == ECG.shape
    assert np.array_equal(curve, counted_one_by_one(ECG, win, paa, alphabet, nr))
    assert curve.min() >= 0 and curve.max() > 0


def test_the_curve_of_the_sample_is_lowest_inside_its_top_discord() -> None:
    """HOT-SAX's top discord of ecg0606 at window 100 starts at 430 (README)."""
    curve = rd.rule_density(ECG, 100)
    assert (int(curve.min()), int(np.median(curve)), int(curve.max())) == (1, 87, 102)
    lowest = rd.lowest_windows(rd.window_means(curve, 100), 100, 3)
    assert [start for start, _ in lowest] == [404, 655, 1615]
    assert lowest[0][1] == pytest.approx(61.70)
    assert 430 < np.argmin(curve[100:-100]) + 100 < 530


def test_the_curve_holds_more_occurrences_at_one_point_than_a_small_integer() -> None:
    """On a slow sine 135 rule occurrences begin at one point: past an 8-bit count of steps."""
    sine = np.sin(2 * np.pi * np.arange(5_000) / 500)
    curve = rd.rule_density(sine, 100, 8, 8)
    assert np.array_equal(curve, counted_one_by_one(sine, 100, 8, 8, "none"))
    assert int(np.abs(np.diff(curve)).max()) == 135
    assert (int(curve.max()), int(curve.sum())) == (243, 784_153)


@pytest.mark.parametrize(
    "series, win, kwargs, error, message",
    [
        ([0, 1, np.inf, 3, 4], 6, {}, ValueError, "series must be finite"),
        (range(5), 6, {"nr_strategy": "bad"}, ValueError, "nr_strategy must be"),
        (range(5), 6, {"alphabet_size": 40}, ValueError, "alphabet_size must be <= 20"),
        (range(5), 6, {"paa_size": 200}, ValueError, "PAA size cannot be greater"),
        (range(5), 6.0, {}, TypeError, "cannot be interpreted as an integer"),
    ],
)
def test_a_long_window_keeps_other_errors(series, win, kwargs, error, message):
    """Before, a window longer than the series hid all five errors behind a flat curve."""
    with pytest.raises(error, match=message):
        rd.rule_density(series, win, **kwargs)


def test_a_series_shorter_than_the_window_has_a_flat_curve_and_no_window() -> None:
    curve = rd.rule_density(np.arange(50.0), 100)
    assert curve.tolist() == [0] * 50
    assert rd.rule_density(np.arange(50.0), 51).tolist() == [0] * 50  # one past the length
    assert rd.window_means(curve, 100).size == 0
    assert rd.lowest_windows(rd.window_means(curve, 100), 100) == []


def test_window_means_are_the_means_of_each_window() -> None:
    curve = np.array([0, 2, 4, 6, 8, 100])
    assert rd.window_means(curve, 2).tolist() == [1, 3, 5, 7, 54]
    assert rd.window_means(curve, 6).tolist() == [20]
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 2_000_000, 500)
    slow = [counts[s : s + 7].mean() for s in range(494)]
    assert rd.window_means(counts, 7).tolist() == pytest.approx(slow, rel=1e-15)
    # a total past 2**31: 3,000 counts of two million
    big = np.full(3_000, 2_000_000, dtype=np.int32)
    assert rd.window_means(big, 2_500).tolist() == [2_000_000.0] * 501


def test_lowest_windows_come_lowest_first_and_two_windows_away_is_far_enough() -> None:
    # window 1: 5 rules out 4 to 6, so 3, two windows before it, is the second stretch
    means = np.array([9.0, 9, 9, 3, 9, 1, 9, 9, 9, 9])
    assert rd.lowest_windows(means, 1, 2) == [(5, 1.0), (3, 3.0)]


def test_lowest_windows_have_no_answer_for_bounds_outside_the_curve() -> None:
    means = np.array([9.0, 9, 4, 9, 4, 9, 9, 4, 9, 9])
    assert rd.lowest_windows(means, 1, 1, last=-5) == []  # not counted from the end
    assert rd.lowest_windows(means, 1, 1, first=-5, last=1) == [(0, 9.0)]
    assert rd.lowest_windows(means, 1, 1, first=8, last=50) == [(8, 9.0)]
    assert rd.lowest_windows(means, 1, 1, first=10) == []
    assert rd.lowest_windows(means, 1, 1, first=0, last=0) == [(0, 9.0)]
    # window 3: 2 rules out 0 to 7, which leaves 8 and 9
    assert rd.lowest_windows(means, 3, 2, first=0, last=9) == [(2, 4.0), (8, 9.0)]


def test_the_script_prints_the_lowest_stretches_and_writes_the_curve(tmp_path, capsys) -> None:
    out = tmp_path / "curve.txt"
    rd.main(["--lowest", "2", "--threshold", "60", "--curve", str(out)])
    assert capsys.readouterr().out.splitlines() == [
        "ecg0606_1.csv: 2,299 points; window 100, PAA 4, alphabet 4, numerosity reduction none",
        "rules covering a point: min 1, median 87, max 102",
        "lowest stretch 1: [404, 504), mean 61.70",
        "lowest stretch 2: [655, 755), mean 78.10",
        "below 60: 174 points in 4 stretches",
        "  [0, 73)",
        "  [434, 449)",
        "  [457, 479)",
        "  [2235, 2299)",
    ]
    assert out.read_text() == "".join(f"{c}\n" for c in counted_one_by_one(ECG, 100, 4, 4, "none"))


def test_the_script_lists_three_stretches_unless_told_otherwise(capsys) -> None:
    rd.main([])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines[2:]] == [f"lowest stretch {k}" for k in (1, 2, 3)]
    rd.main(["--lowest", "0"])
    assert len(capsys.readouterr().out.splitlines()) == 2  # asked for none: nothing to say
    rd.main(["--lowest", "12"])  # the two-window rule leaves room for eight on the sample
    lines = capsys.readouterr().out.splitlines()[2:]
    assert [line.split(":")[0] for line in lines] == [f"lowest stretch {k}" for k in range(1, 9)]


def test_a_negative_count_of_stretches_is_refused() -> None:
    with pytest.raises(SystemExit, match="--lowest needs a count of 0 or more"):
        rd.main(["--lowest", "-1"])


def test_the_marked_stretch_comes_after_the_lowest_stretches(capsys) -> None:
    rd.main(["--lowest", "1", "--mark", "430", "530", "--threshold", "2"])
    curve = counted_one_by_one(ECG, 100, 4, 4, "none")
    assert capsys.readouterr().out.splitlines()[2:] == [
        "lowest stretch 1: [404, 504), mean 61.70",
        f"marked stretch: [430, 530), mean {curve[430:530].mean():.2f}",
        "below 2: 2 points in 1 stretches",
        "  [2297, 2299)",
    ]
    with pytest.raises(SystemExit):
        rd.main(["--mark", "430"])  # a stretch needs both ends


def test_the_script_prints_the_mean_count_of_a_marked_stretch(capsys) -> None:
    rd.main(["--lowest", "0", "--mark", "430", "530"])
    curve = counted_one_by_one(ECG, 100, 4, 4, "none")
    assert capsys.readouterr().out.splitlines()[2:] == [
        f"marked stretch: [430, 530), mean {curve[430:530].mean():.2f}"
    ]
    for start, end in ((-1, 5), (5, 5), (7, 5), (0, len(ECG) + 1)):
        with pytest.raises(SystemExit, match=r"--mark needs 0 <= START < END <= 2299"):
            rd.main(["--mark", f"{start}", f"{end}"])
    rd.main(["--lowest", "0", "--mark", "0", str(len(ECG))])  # the whole series may be marked
    assert capsys.readouterr().out.splitlines()[2] == (
        f"marked stretch: [0, 2299), mean {curve.mean():.2f}"
    )


def test_the_scripts_arguments_reach_the_curve(capsys) -> None:
    rd.main(["--win", "60", "--paa", "3", "--alphabet", "5", "--nr", "exact", "--lowest", "1"])
    lines = capsys.readouterr().out.splitlines()
    curve = counted_one_by_one(ECG, 60, 3, 5, "exact")
    start = min(range(60, len(ECG) - 119), key=lambda s: (curve[s : s + 60].mean(), s))
    assert lines == [
        "ecg0606_1.csv: 2,299 points; window 60, PAA 3, alphabet 5, numerosity reduction exact",
        f"rules covering a point: min {curve.min()}, median {np.median(curve):g}, max {curve.max()}",
        f"lowest stretch 1: [{start}, {start + 60}), mean {curve[start : start + 60].mean():.2f}",
    ]
    # the settings differ from one another, so a swapped or dropped argument shows
    assert not np.array_equal(curve, counted_one_by_one(ECG, 60, 5, 3, "exact"))
    assert not np.array_equal(curve, counted_one_by_one(ECG, 60, 3, 5, "none"))


@pytest.mark.parametrize(
    ("threshold", "listed"),
    [
        ("1", ["below 1: 3 points in 2 stretches", "  [1, 2)", "  [3, 5)"]),
    ],
)
def test_the_threshold_lists_each_stretch_below_it(monkeypatch, capsys, threshold, listed) -> None:
    monkeypatch.setattr(rd, "rule_density", lambda *args: np.array([5, 0, 5, 0, 0, 5]))
    rd.main(["--win", "1", "--threshold", threshold])
    assert capsys.readouterr().out.splitlines()[-len(listed) :] == listed


def test_the_script_reads_a_file_of_numbers(tmp_path, capsys) -> None:
    series = tmp_path / "series.txt"
    series.write_text(",".join(str(v) for v in ECG[:700]) + "\n1.5 2.5\n")
    rd.main([str(series), "--win", "50", "--paa", "3", "--alphabet", "3", "--lowest", "1"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "series.txt: 702 points; window 50, PAA 3, alphabet 3, numerosity reduction none"
    )
    assert lines[2].startswith("lowest stretch 1: [")


def test_the_script_says_when_a_series_is_empty_or_too_short(tmp_path, capsys) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("\n")
    with pytest.raises(SystemExit, match="empty.txt holds no numbers"):
        rd.main([str(empty)])
    short = tmp_path / "short.txt"
    short.write_text(" ".join(str(v) for v in ECG[:250]))
    for count in ("1", "3"):
        rd.main([str(short), "--lowest", count])
        assert capsys.readouterr().out.splitlines()[2:] == [
            "no window of 100 points lies a window away from both ends"
        ]
