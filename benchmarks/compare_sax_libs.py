"""Compare saxpy's SAX conversion with sktime, tslearn, pyts and aeon (README table).

The numeric cells are measured: the breakpoints against the exact normal quantiles, PAA on a
length the word size does not divide, the letter of a value on a breakpoint, the word of a flat
series, z-normalization of a near-flat one, how many whole-series words equal saxpy's, and the
time for 2,000 series. The feature rows are attribute lookups in the place where each library
would keep the feature; a ``False`` written out in ``load`` was confirmed by searching that
library's source at the versions named in the generated stamp. The discords of
``find_discords_brute_force`` and ``find_discords_hotsax`` are checked against stumpy's
distance profiles.

The libraries are not dependencies of saxpy. Run from the repo root in a throwaway
environment::

    uv run --no-project --with . --with tslearn --with pyts --with aeon --with sktime \\
        --with stumpy --with mpmath python benchmarks/compare_sax_libs.py
    ... python benchmarks/compare_sax_libs.py --update-readme

``--update-readme`` replaces the block between ``<!-- compare-libs:start -->`` and
``<!-- compare-libs:end -->`` in README.md.
"""

from __future__ import annotations

import argparse
import datetime
import inspect
import time
import warnings
from importlib.metadata import version

import mpmath
import numpy as np
from discord_bench import environment, replace_block

from saxpy.alphabet import cuts_for_asize
from saxpy.datasets import ecg0606_path
from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax
from saxpy.paa import paa
from saxpy.sax import sax_by_chunking, sax_via_window
from saxpy.znorm import znorm

START, END = "<!-- compare-libs:start -->", "<!-- compare-libs:end -->"
LIBS = ("sktime", "tslearn", "pyts", "aeon")
# how each library is called for the word rows
CALLS = (
    "sktime `SAX`; tslearn `SymbolicAggregateApproximation` after "
    '`TimeSeriesScalerMeanVariance`; pyts `SymbolicAggregateApproximation(strategy="normal")` '
    "after `StandardScaler` and `PiecewiseAggregateApproximation`; aeon `SAX(znormalized=False)`"
)
# (length, word size, alphabet size); 2,000 series each: 1,000 random walks and 1,000 noise
DIVISIBLE = ((128, 8, 4), (128, 16, 8), (128, 32, 10), (256, 4, 3))
NOT_DIVISIBLE = ((100, 8, 4), (150, 7, 5), (97, 10, 6))


def load() -> dict:
    """Import the four libraries; their import-time warnings are not ours to show."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import aeon.distances
        import pyts.classification
        import pyts.metrics
        import sktime.classification.dictionary_based
        import sktime.dists_kernels
        import sktime.transformations.panel.dictionary_based as sktime_panel
        from aeon.transformations.collection.dictionary_based import PAA as AePAA
        from aeon.transformations.collection.dictionary_based import SAX as AeSAX
        from pyts.approximation import PiecewiseAggregateApproximation as PyPAA
        from pyts.approximation import SymbolicAggregateApproximation as PySAX
        from pyts.bag_of_words import BagOfWords
        from pyts.preprocessing import KBinsDiscretizer
        from pyts.preprocessing import StandardScaler as PyScaler
        from scipy.stats import zscore
        from sktime.transformations.paa import PAA as SkPAA
        from sktime.transformations.sax import SAX as SkSAX
        from tslearn.piecewise import PiecewiseAggregateApproximation as TsPAA
        from tslearn.piecewise import SymbolicAggregateApproximation as TsSAX
        from tslearn.piecewise.piecewise import _breakpoints as ts_breakpoints
        from tslearn.preprocessing import TimeSeriesScalerMeanVariance as TsScaler

    def pyts_words(S, w, a, **kw):
        reduced = PyPAA(window_size=None, output_size=w).transform(PyScaler().transform(S))
        return PySAX(n_bins=a, alphabet="ordinal", **kw).transform(reduced)

    def named(module, part: str) -> bool:
        return any(part in name.lower() for name in dir(module))

    legacy = getattr(sktime_panel, "SAXlegacy", None)
    legacy_window = legacy is not None and "window_size" in inspect.signature(legacy).parameters
    return {
        "cuts": {
            "sktime": lambda a: SkSAX(alphabet_size=a)._get_breakpoints(),
            "tslearn": ts_breakpoints,
            "pyts": lambda a: KBinsDiscretizer(n_bins=a, strategy="normal")._compute_bins(
                np.zeros((1, a)), 1, a, "normal"
            ),
            "aeon": lambda a: AeSAX(alphabet_size=a).breakpoints,
        },
        "paa": {
            "sktime": lambda x, w: SkPAA(frames=w).fit_transform(x).ravel(),
            "tslearn": lambda x, w: TsPAA(n_segments=w).fit_transform(x[None])[0, :, 0],
            "pyts": lambda x, w: PyPAA(window_size=None, output_size=w).transform(x[None])[0],
            "aeon": lambda x, w: AePAA(n_segments=w).fit_transform(x[None, None])[0, 0],
        },
        "znorm": {
            "sktime": zscore,  # what its SAX transformer calls
            "tslearn": lambda x: TsScaler().fit_transform(x[None])[0, :, 0],
            "pyts": lambda x: PyScaler().transform(x[None])[0],
            "aeon": lambda x: AeSAX._z_normalize(x[None, None])[0, 0],
        },
        "words": {
            "sktime": lambda S, w, a: np.array(
                [SkSAX(word_size=w, alphabet_size=a).fit_transform(s).ravel() for s in S]
            ),
            "tslearn": lambda S, w, a: TsSAX(n_segments=w, alphabet_size_avg=a).fit_transform(
                TsScaler().fit_transform(S)
            )[:, :, 0],
            "pyts": lambda S, w, a: pyts_words(S, w, a, strategy="normal"),
            "aeon": lambda S, w, a: AeSAX(
                n_segments=w, alphabet_size=a, znormalized=False
            ).fit_transform(S[:, None, :])[:, 0, :],
        },
        "pyts_default": lambda S, w, a: pyts_words(S, w, a),
        # the word of every sliding window of one series, as a list of strings
        "windows": {
            "pyts": lambda x, win, w, a: (
                BagOfWords(
                    window_size=win,
                    word_size=w,
                    n_bins=a,
                    strategy="normal",
                    numerosity_reduction=False,
                )
                .transform(x[None])[0]
                .split(" ")
            ),
            "aeon": lambda x, win, w, a: [
                "".join(chr(97 + int(c)) for c in word)
                for word in np.asarray(
                    AeSAX(
                        n_segments=w, alphabet_size=a, znormalized=False, window_size=win, stride=1
                    ).fit_transform(x[None, None, :])
                ).reshape(-1, w)
            ],
        },
        "features": {
            "Sliding window": {
                "sktime": "only in `SAXlegacy`" if legacy_window else False,
                "tslearn": "window" in " ".join(TsSAX(n_segments=2).get_params()),
                "pyts": hasattr(pyts.bag_of_words, "BagOfWords"),
                "aeon": "window_size" in AeSAX().get_params(),
            },
            "Numeric MINDIST": {
                "sktime": named(sktime.dists_kernels, "mindist"),
                "tslearn": hasattr(TsSAX, "distance_sax"),
                "pyts": named(pyts.metrics, "mindist"),
                "aeon": hasattr(aeon.distances, "mindist_sax_distance"),
            },
            "Inverse transform": {
                "sktime": bool(SkSAX.get_class_tag("capability:inverse_transform")),
                "tslearn": hasattr(TsSAX, "inverse_transform"),
                "pyts": hasattr(PySAX, "inverse_transform"),
                "aeon": hasattr(AeSAX, "inverse_sax"),
            },
            "SAX-VSM": {
                "sktime": named(sktime.classification.dictionary_based, "saxvsm"),
                "tslearn": False,  # no classifier over SAX words
                "pyts": hasattr(pyts.classification, "SAXVSM"),
                # aeon's dictionary classifiers (BOSS, TDE, WEASEL, MUSE, MrSQM, REDCOMETS,
                # MrSEQL) include no SAX-VSM
                "aeon": False,
            },
        },
    }


def saxpy_words(S, w, a):
    return np.array([[ord(c) - 97 for c in sax_by_chunking(s, w, a)] for s in S])


def breakpoints(cuts) -> dict:
    """How many of the 190 breakpoints (alphabets 2 to 20) differ from the correctly rounded
    normal quantile, and by how many ulp at most."""
    mpmath.mp.dps = 60
    out = {name: [0, 0.0] for name in ("saxpy", *cuts)}
    for a in range(2, 21):
        exact = np.array(
            [float(mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(k) / a - 1)) for k in range(1, a)]
        )
        ulp = np.spacing(np.maximum(np.abs(exact), 1e-300))
        for name in out:
            got = cuts_for_asize(a)[1:] if name == "saxpy" else cuts[name](a)
            got = np.asarray(got, float).ravel()
            out[name][0] += int((got != exact).sum())
            out[name][1] = max(out[name][1], float((np.abs(got - exact) / ulp).max()))
    return out


def znorm_kind(z) -> str:
    z = np.asarray(z, float)
    if np.isnan(z).any():
        return "NaN"
    if not z.any():
        return "zeros"
    return "unit variance" if np.isclose(z.std(), 1.0) else "other values"


def letters(indices) -> str:
    return "".join(chr(97 + int(i)) for i in indices)


def word_agreement(words, settings) -> tuple[dict, int, dict]:
    """Per library: words equal to saxpy's over the settings; the total; seconds per setting."""
    rng = np.random.default_rng(3)
    same = dict.fromkeys(words, 0)
    seconds: dict[tuple, dict[str, float]] = {}
    total = 0
    for n, w, a in settings:
        S = np.vstack([np.cumsum(rng.normal(size=(1000, n)), axis=1), rng.normal(size=(1000, n))])
        t0 = time.perf_counter()
        ref = saxpy_words(S, w, a)
        seconds[(n, w, a)] = {"saxpy": time.perf_counter() - t0}
        total += len(S)
        for name, f in words.items():
            f(S[:2], w, a)  # compile, where the library compiles
            t0 = time.perf_counter()
            got = np.asarray(f(S, w, a))
            seconds[(n, w, a)][name] = time.perf_counter() - t0
            same[name] += int((got == ref).all(axis=1).sum())
    return same, total, seconds


def window_differences(windows, ecg, win=100, w=4, a=4) -> tuple[int, dict]:
    """Which sliding-window words of ecg0606 differ from saxpy's, per library."""
    found = sax_via_window(ecg, win, w, a, nr_strategy="none")
    ref = [""] * (len(ecg) - win + 1)
    for word, positions in found.items():
        for i in positions:
            ref[i] = word
    return len(ref), {
        name: [i for i, (x, y) in enumerate(zip(ref, f(ecg, win, w, a), strict=True)) if x != y]
        for name, f in windows.items()
    }


def discords_against_stumpy(ecg, m=100, k=3) -> bool:
    """saxpy's brute-force and HOT-SAX discords are the k windows with the largest
    nearest-neighbour distance in stumpy's distance profiles under saxpy's exclusion zone
    (|i - j| < m, one window; stumpy's default is a quarter of a window)."""
    import stumpy

    nw = len(ecg) - m + 1
    idx = np.arange(nw)
    mp = np.empty(nw)
    for i in range(nw):
        dp = stumpy.mass(ecg[i : i + m], ecg)
        dp[np.abs(idx - i) < m] = np.inf
        mp[i] = dp.min()
    live = np.ones(nw, bool)
    want = []
    for _ in range(k):
        i = int(np.where(live, mp, -np.inf).argmax())
        want.append((i, mp[i]))
        live[max(0, i - m + 1) : i + m] = False
    for found in (
        find_discords_brute_force(ecg, m, num_discords=k),
        find_discords_hotsax(ecg, m, num_discords=k, paa_size=3, alphabet_size=3),
    ):
        if [int(i) for i, _ in found] != [i for i, _ in want]:
            return False
        if not np.allclose([d for _, d in found], [d for _, d in want], rtol=0, atol=1e-6):
            return False
    return True


def fmt(x) -> str:
    return "[" + ", ".join(f"{v:g}" for v in np.round(np.asarray(x, float), 4)) + "]"


def ms(seconds: list[float]) -> str:
    lo, hi = min(seconds) * 1e3, max(seconds) * 1e3
    return f"{lo:.0f}–{hi:.0f} ms" if round(lo) != round(hi) else f"{lo:.0f} ms"


def block(lib: dict, command: str) -> str:
    ecg = np.genfromtxt(ecg0606_path(), delimiter=",")
    cuts = breakpoints(lib["cuts"])
    ramp = np.arange(10.0)
    on_cut = np.array([[1, -1, 2, -2, 5, -5, 3, -3.0]])  # every segment mean is exactly 0
    flat, near_flat = np.full(8, 5.0), 5 + 0.001 * np.arange(8.0)
    words = {"saxpy": saxpy_words, **lib["words"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # alphabet 4 has a breakpoint at 0: index 2 is the letter above it, 1 the letter below
        tie = {
            n: "above" if np.asarray(f(on_cut, 4, 4))[0, 0] == 2 else "below"
            for n, f in words.items()
        }
        flat_word = {
            n: f"`{letters(np.asarray(f(flat[None], 4, 4))[0])}`" for n, f in words.items()
        }
        for n, f in lib["znorm"].items():  # say why, where a flat series is not zeros
            if znorm_kind(f(flat)) == "NaN":
                flat_word[n] += " (its z-normalization is NaN)"
        same_div, n_div, sec = word_agreement(lib["words"], DIVISIBLE)
        same_not, n_not, _ = word_agreement(lib["words"], NOT_DIVISIBLE)
        default_pyts, _, _ = word_agreement({"pyts": lib["pyts_default"]}, DIVISIBLE)
        nears = {n: znorm_kind(f(near_flat)) for n, f in {"saxpy": znorm, **lib["znorm"]}.items()}
        paas = {n: fmt(f(ramp, 3)) for n, f in {"saxpy": paa, **lib["paa"]}.items()}
        stumpy_ok = discords_against_stumpy(ecg)
        n_windows, differing = window_differences(lib["windows"], ecg)
    pyts_agree = (
        f'{same_div["pyts"]:,} with `strategy="normal"`, {default_pyts["pyts"]:,} by default'
    )
    time_128 = {n: ms([t[n] for (length, _, _), t in sec.items() if length == 128]) for n in words}
    yes_no = {True: "yes", False: "no"}
    features = {
        label: {n: yes_no.get(v, v) for n, v in cells.items()}
        for label, cells in lib["features"].items()
    }

    def row(label, cells, saxpy_cell=None):
        saxpy_cell = cells["saxpy"] if saxpy_cell is None else saxpy_cell
        return f"| {label} | {saxpy_cell} | " + " | ".join(str(cells[n]) for n in LIBS) + " |"

    env = environment()
    # scipy supplies the other libraries' breakpoints (norm.ppf) and sktime's z-normalization
    versions = ", ".join(f"{name} {version(name)}" for name in (*LIBS, "stumpy", "scipy"))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return "\n".join(
        [
            f"_Generated {stamp} by `{command}` (saxpy {env['saxpy']} ({env['git']}), {versions}, "
            f"Python {env['python']}, NumPy {env['numpy']}, {env['cpu']})._",
            "",
            "| | saxpy | " + " | ".join(LIBS) + " |",
            "|---|---|" + "---|" * len(LIBS),
            row(
                "Breakpoints that differ from the correctly rounded quantile (of 190)",
                {n: f"{k}, by up to {u:.0f} ulp" if k else "0" for n, (k, u) in cuts.items()},
            ),
            row("A value exactly on a breakpoint gets the letter", tie),
            row("Word of a flat series (alphabet 4)", flat_word),
            row("z-normalizing a near-flat series (SD 0.002) gives", nears),
            row("PAA of 0, 1, …, 9 in 3 segments", paas),
            row(
                f"Words equal to saxpy's, length a multiple of the word size (of {n_div:,})",
                {n: pyts_agree if n == "pyts" else f"{same_div[n]:,}" for n in LIBS},
                "",
            ),
            row(
                f"Words equal to saxpy's, other lengths (of {n_not:,})",
                {n: f"{same_not[n]:,}" for n in LIBS},
                "",
            ),
            row("Sliding window", features["Sliding window"], "yes"),
            row("Numeric MINDIST", features["Numeric MINDIST"], "no"),
            row("Inverse transform", features["Inverse transform"], "no"),
            row("SAX-VSM", features["SAX-VSM"], "yes"),
            row(
                "HOT-SAX and RRA discords",
                {
                    **dict.fromkeys(LIBS, "no"),
                    "aeon": "no (it has the discord detectors "
                    "MERLIN, MADRID, DAMP, STOMP and LeftSTAMPi)",
                },
                "yes",
            ),
            row("Time for 2,000 series of 128 points", time_128),
            "",
            f"The word rows call {CALLS}. "
            "saxpy's brute-force and HOT-SAX discords on ecg0606 (window 100, three discords) "
            f"{'are' if stumpy_ok else 'ARE NOT'} the three windows with the largest "
            "nearest-neighbour distance in stumpy's distance profiles under saxpy's exclusion "
            "zone (one window; stumpy's default is a quarter of one): the same positions, and "
            "distances equal to within 1e-6. "
            f"Of the {n_windows:,} sliding-window words of ecg0606 (window 100, PAA 4, alphabet "
            "4), "
            + " and ".join(
                f"{len(at)} differ{'s' * (len(at) == 1)} in {name} (window{'s' * (len(at) != 1)} "
                f"{', '.join(map(str, at))})"
                for name, at in differing.items()
            )
            + ".",
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()
    command = (
        "uv run --no-project --with . --with tslearn --with pyts --with aeon --with sktime "
        "--with stumpy --with mpmath python benchmarks/compare_sax_libs.py"
    )
    if args.update_readme:
        command += " --update-readme"
    text = block(load(), command)
    print(text)
    if args.update_readme:
        print(f"\nupdated {replace_block(START, END, text)}")


if __name__ == "__main__":
    main()
