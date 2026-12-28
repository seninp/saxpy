"""The rule density curve of a time series: compute it, find its lowest stretch, draw it.

The curve counts, at each point of a series, the occurrences of grammar rules that cover it
(after Senin et al., EDBT 2015; here the grammar is RePair's, and numerosity reduction is off
by default). A stretch that few rules cover is one the grammar found little repetition in,
which makes it a candidate anomaly; no distance is computed. ``find_discords_rra`` builds the
same counts for its own use.

Usage, from the repo root::

    uv run python benchmarks/rule_density.py                  # the bundled ecg0606 sample
    uv run python benchmarks/rule_density.py SERIES.txt --win 120 --paa 6 --alphabet 4
    uv run --with matplotlib python benchmarks/rule_density.py --plot density.png

``SERIES.txt`` holds one number a line, or numbers separated by blanks or commas. The script
prints the lowest stretches of the curve; ``--curve FILE`` writes the counts, one a line, and
``--plot FILE`` draws the series over its curve (PNG, PDF or SVG by the file's suffix).
matplotlib is needed for ``--plot`` only and is not a dependency of saxpy.

Read the curve with two things in mind. Its height depends on the SAX parameters, so a
threshold found for one setting does not carry to another. The first and the last window are
covered by fewer rules by construction; the lowest stretches are sought away from them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from saxpy import ecg0606_path
from saxpy.repair import str_to_repair_grammar
from saxpy.rra import _run_end
from saxpy.sax import sax_via_window


def rule_density(series, win_size, paa_size=4, alphabet_size=4, nr_strategy="none") -> np.ndarray:
    """The number of rule occurrences that cover each point of ``series``.

    An occurrence of the words a to b covers the points from the start of word a's window to
    the end of the last window word b stands for (word b's own window without numerosity
    reduction), as in ``find_discords_rra``. R0, the whole string, is not a rule.
    """
    try:
        words = sax_via_window(
            series, win_size, paa_size, alphabet_size=alphabet_size, nr_strategy=nr_strategy
        )
    except ValueError as error:
        if str(error) != "win_size cannot exceed the series length.":
            raise
        words = {}  # a series shorter than the window has no word; any other error is raised
    word_at = {position: word for word, positions in words.items() for position in positions}
    starts = sorted(word_at)
    steps = np.zeros(len(series) + 1, dtype=np.int64)  # +1 where a cover begins, -1 where it ends
    if starts:
        grammar = str_to_repair_grammar(" ".join(word_at[p] for p in starts))
        for rule_id, rule in grammar.items():
            if rule_id != 0:
                for first, last in rule.intervals:
                    steps[starts[first]] += 1
                    steps[_run_end(starts, last, len(series), win_size)] -= 1
    return np.cumsum(steps[:-1])


def window_means(curve, win_size) -> np.ndarray:
    """The mean of an integer ``curve`` over each window ``[s, s + win_size)``; empty if none fits."""
    if len(curve) < win_size:
        return np.empty(0)
    total = np.concatenate(([0], np.cumsum(curve, dtype=np.int64)))
    return (total[win_size:] - total[:-win_size]) / win_size


def lowest_windows(means, win_size, count=1, first=None, last=None) -> list[tuple[int, float]]:
    """Up to ``count`` window starts with the lowest means, lowest first, as (start, mean).

    Only starts in ``[first, last]`` are considered; by default that leaves out the windows
    within one window of either end. Each window chosen rules out the starts within two
    windows of its own, so that two stretches are at least a window apart and the flanks of
    one valley are not listed as further stretches. Of equal means the earliest start wins.
    """
    first = max(win_size if first is None else first, 0)
    last = min(len(means) - 1 - win_size if last is None else last, len(means) - 1)
    free = np.zeros(len(means), dtype=bool)
    if first <= last:
        free[first : last + 1] = True
    found: list[tuple[int, float]] = []
    while len(found) < count and free.any():
        start = int(np.flatnonzero(free)[np.argmin(means[free])])
        found.append((start, float(means[start])))
        free[max(start - 2 * win_size + 1, 0) : start + 2 * win_size] = False
    return found


def read_series(path: Path) -> np.ndarray:
    return np.array(path.read_text().replace(",", " ").split(), dtype=float)


def draw(
    series, curve, win_size, lowest, path: Path, title: str, threshold=None, mark=None
) -> None:
    """The series above its rule density curve, with the lowest stretches marked in both.

    ``mark`` is a (start, end) stretch known beforehand, a labelled event for example; it is
    drawn in a second colour and named above the picture.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, quiet, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    style = {
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": quiet,
        "axes.edgecolor": "#cccccc",
        "xtick.color": quiet,
        "ytick.color": quiet,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
    with plt.rc_context(style):
        fig, (top, bottom) = plt.subplots(
            2, 1, sharex=True, figsize=(10, 5.4), gridspec_kw={"height_ratios": [3, 2]}
        )
        x = np.arange(len(series))
        top.plot(x, series, color=blue, linewidth=1)
        top.set_ylabel("series")
        fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=ink)
        # the first three stretches fit on the line above the picture; main() prints them all
        listed = " · ".join(
            f"{rank}: {start}–{start + win_size} (mean {mean:.1f})"
            for rank, (start, mean) in enumerate(lowest[:3], 1)
        )
        note = f"lowest stretches of the curve, away from its ends: {listed}" if lowest else ""
        # the pads leave room for the names of the bands: numerals above the series, the word
        # "marked" above the curve
        top.set_title(note, loc="left", fontsize=8, color=quiet, pad=14)
        below = [] if mark is None else [f"marked: {mark[0]}–{mark[1]}"]
        if threshold is not None:
            below.append(f"dashed line: threshold {threshold:g}")
        bottom.set_title(" · ".join(below), loc="left", fontsize=8, color=quiet, pad=14)
        bottom.fill_between(x, curve, step="post", color=blue, alpha=0.1, linewidth=0)
        bottom.step(x, curve, where="post", color=blue, linewidth=1)
        bottom.set_ylabel("rule density:\nRePair rules over the point")
        bottom.set_xlabel("position")
        bottom.set_ylim(bottom=0)
        bottom.set_xlim(0, len(series) - 1)
        bands = [
            (start, start + win_size, quiet, 0.14, str(rank), top)
            for rank, (start, _) in enumerate(lowest, 1)
        ]
        if mark is not None:
            bands.append((mark[0], mark[1], orange, 0.3, "marked", bottom))
        for start, end, colour, alpha, name, named_above in bands:
            for axis in (top, bottom):
                axis.axvspan(start, end, color=colour, alpha=alpha, linewidth=0)
            named_above.annotate(
                name,
                ((start + end) / 2, 1),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=ink,
            )
        if threshold is not None:
            bottom.axhline(threshold, color=quiet, linewidth=1, dashes=(6, 4))
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "series", nargs="?", type=Path, help="a text file of numbers (default: ecg0606)"
    )
    ap.add_argument("--win", type=int, default=100, help="sliding window (default 100)")
    ap.add_argument("--paa", type=int, default=4, help="PAA size (default 4)")
    ap.add_argument("--alphabet", type=int, default=4, help="alphabet size (default 4)")
    ap.add_argument(
        "--nr",
        default="none",
        choices=["none", "exact", "mindist"],
        help="numerosity reduction (default none)",
    )
    ap.add_argument("--lowest", type=int, default=3, help="how many lowest stretches (default 3)")
    ap.add_argument("--threshold", type=float, help="also list the stretches below this count")
    ap.add_argument(
        "--mark",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="a stretch [START, END) known beforehand: print its mean count and mark it in the plot",
    )
    ap.add_argument("--curve", type=Path, help="write the curve here, one count a line")
    ap.add_argument("--plot", type=Path, help="draw the series and the curve here")
    args = ap.parse_args(argv)

    if args.lowest < 0:
        raise SystemExit("--lowest needs a count of 0 or more")
    path = args.series or Path(ecg0606_path())
    series = read_series(path)
    if not len(series):
        raise SystemExit(f"{path} holds no numbers")
    if args.mark and not 0 <= args.mark[0] < args.mark[1] <= len(series):
        raise SystemExit(f"--mark needs 0 <= START < END <= {len(series)}")
    curve = rule_density(series, args.win, args.paa, args.alphabet, args.nr)
    lowest = lowest_windows(window_means(curve, args.win), args.win, args.lowest)
    setting = (
        f"window {args.win}, PAA {args.paa}, alphabet {args.alphabet}, "
        f"numerosity reduction {args.nr}"
    )
    print(f"{path.name}: {len(series):,} points; {setting}")
    print(
        f"rules covering a point: min {curve.min()}, median {np.median(curve):g}, max {curve.max()}"
    )
    for rank, (start, mean) in enumerate(lowest, 1):
        print(f"lowest stretch {rank}: [{start}, {start + args.win}), mean {mean:.2f}")
    if not lowest and args.lowest:
        print(f"no window of {args.win} points lies a window away from both ends")
    if args.mark:
        start, end = args.mark
        print(f"marked stretch: [{start}, {end}), mean {curve[start:end].mean():.2f}")
    if args.threshold is not None:
        below = np.flatnonzero(curve < args.threshold)
        runs = np.split(below, np.flatnonzero(np.diff(below) > 1) + 1) if len(below) else []
        print(f"below {args.threshold:g}: {len(below):,} points in {len(runs)} stretches")
        for run in runs:
            print(f"  [{run[0]}, {run[-1] + 1})")
    if args.curve:
        args.curve.write_text("".join(f"{count}\n" for count in curve))
    if args.plot:
        title = f"{path.name}: {setting}"
        draw(series, curve, args.win, lowest, args.plot, title, args.threshold, args.mark)
        print(f"drawn: {args.plot}")


if __name__ == "__main__":
    main()
