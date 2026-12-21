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
    [(100, 4, 4, "none"), (100, 8, 8, "none"), (60, 3, 3, "exact"), (120, 6, 4, "mindist")],
)
def test_the_curve_counts_the_rule_occurrences_over_each_point(win, paa, alphabet, nr) -> None:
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


def test_a_series_shorter_than_the_window_has_a_flat_curve_and_no_window() -> None:
    curve = rd.rule_density(np.arange(50.0), 100)
    assert curve.tolist() == [0] * 50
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


def test_lowest_windows_leave_out_the_ends_and_lie_a_window_apart() -> None:
    means = np.array([0.0, 9, 9, 5, 9, 1, 9, 9, 9, 2, 9, 3, 9, 9, 0])
    # window 2: starts 2 to 12 count; 5 rules out 2 to 8, then 9 rules out the rest
    assert rd.lowest_windows(means, 2, 1) == [(5, 1.0)]
    assert rd.lowest_windows(means, 2, 3) == [(5, 1.0), (9, 2.0)]
    # window 3: starts 3 to 11 count; 5 rules out 3 to 10, which leaves 11
    assert rd.lowest_windows(means, 3, 3) == [(5, 1.0), (11, 3.0)]


def test_lowest_windows_come_lowest_first_and_two_windows_away_is_far_enough() -> None:
    # window 1: 5 rules out 4 to 6, so 3, two windows before it, is the second stretch
    means = np.array([9.0, 9, 9, 3, 9, 1, 9, 9, 9, 9])
    assert rd.lowest_windows(means, 1, 2) == [(5, 1.0), (3, 3.0)]


def test_lowest_windows_take_the_first_of_equal_means_and_respect_the_bounds() -> None:
    means = np.array([9.0, 9, 4, 9, 4, 9, 9, 4, 9, 9])
    assert rd.lowest_windows(means, 1, 1) == [(2, 4.0)]
    assert rd.lowest_windows(means, 1, 1, first=3) == [(4, 4.0)]
    assert rd.lowest_windows(means, 1, 1, first=5, last=6) == [(5, 9.0)]
    assert rd.lowest_windows(means, 1, 1, first=7, last=6) == []
    # 2 rules out 1 to 3, 4 rules out 3 to 5, 7 rules out 6 to 8: nothing is left for a fourth
    assert rd.lowest_windows(means, 1, 9) == [(2, 4.0), (4, 4.0), (7, 4.0)]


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
        ("0", ["below 0: 0 points in 0 stretches"]),
        ("6", ["below 6: 6 points in 1 stretches", "  [0, 6)"]),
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


def test_the_script_draws_the_series_and_the_curve(tmp_path, capsys) -> None:
    pytest.importorskip("matplotlib")
    plot = tmp_path / "density.png"
    options = ["--paa", "8", "--alphabet", "8", "--threshold", "10", "--mark", "430", "530"]
    rd.main([*options, "--lowest", "5", "--plot", str(plot)])
    assert capsys.readouterr().out.splitlines()[-1] == f"drawn: {plot}"
    data = plot.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert (width, height) == (1500, 810)  # 10 by 5.4 inches at 150 dots an inch
    assert data[-12:-8] == b"\x00\x00\x00\x00" and data[-8:-4] == b"IEND"
    assert len(data) > 50_000


def test_the_picture_shows_the_stretches_the_mark_and_the_threshold(monkeypatch, tmp_path) -> None:
    """What the figure holds, read from its artists rather than from its pixels."""
    pytest.importorskip("matplotlib")
    from matplotlib.colors import to_hex
    from matplotlib.figure import Figure

    def band(patch) -> tuple:
        """(start, width, colour) of a band: a Polygon before matplotlib 3.9, a Rectangle after."""
        xs = patch.get_path().transformed(patch.get_patch_transform()).vertices[:, 0]
        return (round(xs.min()), round(xs.max() - xs.min()), to_hex(patch.get_facecolor()))

    drawn = []
    monkeypatch.setattr(Figure, "savefig", lambda figure, *args, **kwargs: drawn.append(figure))
    options = ["--paa", "8", "--alphabet", "8", "--lowest", "5", "--threshold", "10"]
    rd.main([*options, "--mark", "300", "420", "--plot", str(tmp_path / "unused.png")])
    (figure,) = drawn
    top, bottom = figure.axes
    assert figure.get_suptitle() == (
        "ecg0606_1.csv: window 100, PAA 8, alphabet 8, numerosity reduction none"
    )
    assert top.get_title(loc="left") == (
        "lowest stretches of the curve, away from its ends: 1: 396–496 (mean 4.4) · "
        "2: 2077–2177 (mean 33.0) · 3: 1035–1135 (mean 37.7)"
    )
    assert bottom.get_title(loc="left") == "marked: 300–420 · dashed line: threshold 10"
    for axis in (top, bottom):
        bands = [band(p) for p in axis.patches]
        grey = [(start, 100, "#666666") for start in (396, 2077, 1035, 610, 1621)]
        assert bands == [*grey, (300, 120, "#f47230")]
    assert [t.get_text() for t in top.texts] == ["1", "2", "3", "4", "5"]
    assert [t.get_text() for t in bottom.texts] == ["marked"]
    assert [t.xy[0] for t in top.texts] == [446, 2127, 1085, 660, 1671]
    assert bottom.texts[0].xy[0] == 360
    (dashed,) = [line for line in bottom.lines if line.get_linestyle() == "--"]
    assert list(dashed.get_ydata()) == [10, 10]
