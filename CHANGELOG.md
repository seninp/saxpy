# Changelog

All notable changes to saxpy are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- **RRA reports a grammar-rule interval only if an interval of its length starts outside its
  exclusion zone** — since 2.0.0, a rule interval whose zone `[start - length, end)` left no
  interval of its own length could still win: its nearest neighbour was a shorter or longer
  interval resampled to its length, at a distance the resampling made up. On a periodic
  series that was the longest rule interval: `sin(2 * pi * t / 50)` (600 points, w 50, PAA 4,
  alphabet 4, `"none"`) gave [203, 452) at 0.1418 on master and [251, 500) at 0.1417 in 2.0.0
  and 2.1.0. It now gives [0, 51) at 0.0179, whose closest interval of length 51, [301, 352),
  is one sample out of phase; jmotif-R gives the same. Such an interval is still a neighbour
  of the others, and zero-coverage runs (rule `-1`) stay candidates. On 60 random walks
  (`default_rng(0..59)`, n 300, w 30, PAA 4, alphabet 4) the top discord changes in none with
  `"none"`, 1 with `"exact"` and 3 with `"mindist"`, where a rule's occurrences can differ in
  length. An exactly tiled pattern and the repeated sine in the tests now give no discord and
  [0, 53) at 0.0403 (was [4, 253) at 0.142). On 120 walks the three discords equal an
  exhaustive search under this rule.
- **`cv_error` and `optimize_parameters` default to `random_state=0`** — since 2.0.0, k-fold
  CV without a seed drew new folds on every call (six calls on one data set could give six
  different errors), so DIRECT compared points under different splits. Every call now
  uses the same folds unless the caller passes another seed; `None` still draws new folds.
  Leave-one-out CV, the default, does not shuffle and does not change.
- **An unknown `nr_strategy` or `sax_type` is an error** — since the first release
  (1.0.1.dev167, 2018), any `nr_strategy` other than `"exact"` and `"mindist"` meant no
  reduction (in 2.1.0, `"EXACT"` kept all 191 windows of a 200-point walk at w 10, PAA 3, where
  `"exact"` keeps 104), and since 2.0.0 any other `sax_type` ran the 1-D branch
  (`paa([1, 2, 3, 4], 2, "bogus")` gave `[1.5, 3.5]`). `sax_via_window`, and
  through it every SAX, discord and SAX-VSM function, now raises `ValueError: nr_strategy must
  be one of 'exact', 'mindist', 'none' or None, got 'EXACT'` or `sax_type must be one of
  'unidim', 'independent', 'energy' or 'repeat', got ...`; `paa` raises the second. `"none"`,
  the RRA default, is accepted and means `None`. `cv_error`, `optimize_parameters` and
  `find_discords_hotsax` check before any other work.
- **A series is converted to a float array first: `None` is NaN, a string is an error** —
  every function that imputes NaN now converts its input before imputing. `None` became NaN
  only after imputation, so on master its window became zeros: `sax_by_chunking([None, 1, 2,
  3], 2)` gave `bb`, 2.1.0 gave `cc` and 2.0.0 raised `TypeError`; it now gives `ac`, the
  words of `[1, 1, 2, 3]`. A string raised `TypeError` in 2.0.0 and was parsed in 2.1.0 and on
  master (`['nan', '1', '2', '3']` gave `cc` and `bb`); it now raises
  `ValueError: series must be numeric, got 'nan' at index 0`. `interpolate_nan` follows the
  same rules.
- **`train_tfidf` takes series of different lengths** — since 2.0.0 it stacked each class into
  one array and raised `ValueError: setting an array element with a sequence` for a class
  whose series differ in length, although `load_ucr_data` reads such files.
- **`load_ucr_data` keeps labels as written** — since 2.0.0 every numeric label was rounded,
  so 1.5, 2 and 2.4999 loaded as one class `"2"`; a label went through float, so
  10000000000000001 and 10000000000000000 also loaded as one class; and `inf` raised
  `OverflowError`. A whole number in decimal notation is still normalized to its digits
  (`1.0000000e+000`, `1.0`, `01` and `+1` are `"1"`), now exactly, so those two stay apart;
  any other label is kept as written (`1.5` and `1.50` are two classes). A label that is
  infinite or NaN in any spelling raises `ValueError` naming the file and line: that includes
  `nan` and `NaN`, which 2.0.0 and 2.1.0 loaded as a class of their own. A series value that
  is not a number (`NA`) raises `ValueError` naming the file and line too, where it raised
  `could not convert string to float` alone. jMotif Java truncates a numeric label to an
  integer (`1.5` reads as `1`), so its classes can differ from saxpy's.
- **Every discord search takes `None`, an int >= 0 or a `numpy.random.Generator`** — 2.0.0
  to 2.1.0 brute force and RRA passed `random_state` to `random.Random`. On Python 3.11 and
  later that raised `TypeError` for a Generator, a NumPy integer such as `np.int64(3)`, a
  `SeedSequence`, a bit generator such as `PCG64` and a `RandomState`; on Python 3.10 it took
  any hashable object and seeded from its hash, with a `DeprecationWarning`. HOT-SAX took a
  Generator and a NumPy integer on every Python. NumPy integers and Generators now work in all
  three on every Python. A Generator seeds brute force's and RRA's own `random.Random` from one
  draw; brute force and RRA still take a `random.Random` too, HOT-SAX does not. Results do not
  depend on the seed, and every seed that is still accepted gives the discords it gave. All
  three searches now check `random_state` before any other work:
  - A negative int raises `ValueError: random_state must be an int >= 0, got -1` (ruling 58).
    In 2.1.0 HOT-SAX raised NumPy's `ValueError: expected non-negative integer` for -1 and
    `np.int64(-1)`, while brute force and RRA ran with -1 (`random.Random` takes the absolute
    value), and with `np.int64(-1)` on Python 3.10 only; on 3.11 and later that raised the
    `TypeError` above.
  - `True` and `False` raise `TypeError`. In 2.1.0 all three searches took them as seeds 1 and
    0, on every Python.
  - Any other type raises `TypeError` naming the accepted ones: brute force and RRA no longer
    take a float, a str or bytes, which they passed to `random.Random`, nor on Python 3.10 any
    other hashable object, and HOT-SAX no longer takes a sequence of ints (`[1, 2]`), a
    `SeedSequence`, a bit generator such as `PCG64` or a `RandomState`, which it passed to
    `numpy.random.default_rng` (its docstring named an int or a Generator).
  - Brute force and RRA used to check the seed after imputing the series, RRA after building
    its grammar; a bad seed with a bad series now gets the seed's error.
- **A `num_discords` below 1 or not an int raises,** in all three searches before the series is
  imputed: `ValueError: num_discords must be an int >= 1, got 0` for 0 or a negative int,
  `TypeError` for `True`, `False` and a float. 2.1.0 returned `[]` below 1 and took `True` as 1
  and `2.0` as 2 (#46).
- **`saxpy.znorm` and `saxpy.paa` are always the functions** — in every release
  `from saxpy import znorm` gave the module; from 2.0.1 to 2.1.0 `saxpy.znorm` gave the
  function only on its first access (the lazy export then loaded the submodule, which
  replaced it), and importing a submodule such as `saxpy.sax` replaced it too. Code that used
  `from saxpy import znorm` and then `znorm.znorm(x)` must now call `znorm(x)`.
  `import saxpy.znorm as m` and `import saxpy.paa as m` now bind the functions too, because
  that form reads the package attribute; import the modules with
  `importlib.import_module("saxpy.znorm")` or `from saxpy.znorm import ...`. The znorm and
  insect notebooks are updated.
- **Wrong-shape input gives a message** — `znorm` on a 3-D array raises `ValueError: znorm
  takes a 1-D series or a 2-D (time, dims) array` (master: a bare `AssertionError`, gone under
  `python -O`; 2.1.0: `m has more than 2 dimensions`); `paa(..., "repeat")` and
  `sax_via_window(..., sax_type="independent")` or `"repeat"` on a 1-D series raise
  `ValueError` where they raised `IndexError`.
- **`inf` and `-inf` in a series are rejected** — every function that imputes NaN (listed in
  the NaN entry below) and `interpolate_nan` itself now raise
  `ValueError: series must be finite, got Inf at index N` (or `-Inf`) for the first infinite
  value, before any NaN is filled in. N counts from 0; a 2-D series gives `(row, column)`.
  jmotif-sax and jmotif-R use the same message. Before, an infinite value was kept: a window
  holding it z-normalized to zeros, and a NaN next to it stayed NaN. On a random walk
  (`default_rng(7)`, 200 points) with `inf` at 120, `sax_by_chunking(x, 8, 4)` gave
  `cccccccc` (`dccccbaa` without it), and brute force and HOT-SAX (w = 20) reported
  (47, 4.472) and (73, 4.472), the distance of the zero window, instead of (48, 4.639) and
  (73, 4.565). The NaN entry below, as first written, said infinities are left as they are.
- **A NaN gap whose fill overflows is rejected** — the interpolation computes
  `x[i0] + (x[i1] - x[i0]) * (k - i0) / (i1 - i0)` in that order, and the difference or the
  product can overflow: `[1.7e308, nan, -1.7e308]` overflows in the difference, and
  `[0, nan, nan, 1e308]` in the product `1e308 * 2` at index 2, although the exact fill there,
  6.67e307, is finite. No release has NaN imputation; on master, `interpolate_nan` returned
  `[1.7e308, -inf, -1.7e308]` and `[0, 3.33e307, inf, 1e308]`. Every function that imputes NaN
  now raises `ValueError: series must be finite, got -Inf at index 1` (or `Inf`), naming the
  first filled position that is not finite, counted from 0; a 2-D series gives `(row, column)`.
  jmotif-sax and jmotif-R master compute the fill in the same order and check it the same
  way. A gap whose computation stays finite, such as `[8e307, nan, -8e307]`, is still filled
  (`0.0`). Other imputed values keep their bits: the vectors shared with jmotif-sax and
  jmotif-R hash as before.
- **RRA compares a candidate with every interval outside its exclusion zone** — since 2.0.0,
  after comparing an occurrence of the candidate's own rule, RRA skipped every interval that
  starts where that occurrence starts, including intervals of other rules and other lengths.
  It could miss a candidate's nearest neighbour, overstate its `nn_distance` and report the
  wrong discord. RRA now skips only intervals whose start lies in the candidate's exclusion
  zone `[start - length, end)`. Against an exhaustive search over the same candidate
  intervals, the top discord differed in 2 of 100 random walks (`default_rng(1..100)`,
  n = 200, w = 20, PAA 3, alphabet 3, `"none"`) and in 5 of R's `set.seed(1..100)` walks,
  with `nn_distance` overstated by up to 9.5%; on 40 walks (`default_rng(0..39)`, n = 300,
  w = 30, PAA 4, alphabet 4, three discords) run with each of the three strategies, the
  discord spans differed in 6 of the 120 runs (1, 5 and 0 with `"none"`, `"exact"` and
  `"mindist"`), and the spans or the distance bits in 11. Now all of them match. The
  README's ecg0606 example changes its second discord from [311, 418) at 0.0437 to
  [315, 418) at 0.0413; the ecg0606 results the tests pin at w = 100, 120 and 150 do not
  change. On 23 test series (w = 24, PAA 4, alphabet 4, three discords) 6 results change, each
  to the exhaustive answer. RRA does a little more work: on ecg0606 (w = 100, PAA 4,
  alphabet 4, two discords) it computes 37,379 distances, where master before this change
  computed 36,141, and the README call takes 0.57 s instead of 0.55 s (median of 21 runs).
  jmotif-R and GrammarViz make the same change in their next releases.
- **SAX-VSM cosine sums run in sorted word order** — since 2.0.0, `cosine_measure` summed over
  a set of words, whose order follows the per-process string-hash seed, so distances changed
  in the last bits from one Python process to the next. Two classes tied in exact arithmetic
  could come out equal, A ahead or B ahead, so `classify_series` returned `None`, `'A'` or
  `'B'` for the same input (on the tie in `tests/test_vsm_hashseed.py`, 2.0.0 and 2.1.0 on
  Python 3.12 put B ahead at `PYTHONHASHSEED=0`, A ahead at 3, and tie at 5). The sums now
  run over the sorted words, so `cosine_distance`, `cosine_similarity`, `classify_series`,
  `classification_accuracy`, `cv_error` and `optimize_parameters` give the same bits in every
  process. On 20 two-class data sets the
  labels, accuracies and CV errors are those of master; the distance bits differ from a given
  master run in 17 of the 20, as two master runs differ from each other.
- **Dependency lower bounds** — `numpy>=1.22`, `scipy>=1.9` and `scikit-learn>=1.4.2`. With
  scipy 1.8 saxpy installed and then `from saxpy import cv_error` failed (`scipy.optimize.direct`
  is new in scipy 1.9). scikit-learn 1.4.0 and earlier cluster SAX-REPEAT vectors differently:
  the `sax_via_window` doctest gives `{'ab': [0, 1]}` there and `{'ac': [0, 1]}` from 1.4.1.post1
  on. The test suite passes with numpy 1.22.0, scipy 1.9.0 and scikit-learn 1.4.2 on Python
  3.10. `KMeans` now gets `n_init=1` explicitly, the value its default `"auto"` takes since
  scikit-learn 1.4; words do not change.
- **Every discord search checks `win_size`** — in brute force, HOT-SAX and RRA a window
  longer than the series raises `ValueError: win_size cannot exceed the series length.`, and
  one that is not an integer of at least 1, or is `True` or `False`, raises
  `ValueError: win_size must be a positive integer.` RRA had both messages but raised
  `TypeError` for `20.0`, and all three took `True` as a window of 1. Before the check,
  a window longer than the series made brute force return `[]` in 2.1.0 and fail inside NumPy
  on master (`cannot reshape array of size 0 into shape (0,newaxis)` at w = n + 1,
  `can only specify one unknown dimension` from n + 2); HOT-SAX returned `[]` in both. A
  window of 0 or less gave `Cannot z-normalize an empty series.`, and `20.0` gave a
  `TypeError`.
- **The alphabet cuts are the correctly rounded normal quantiles** — `cuts_for_asize` returned
  `scipy.stats.norm.ppf(k / a)`, which is off by up to 7 units in the last place: 116 of the
  190 cuts for sizes 2 to 20 differ from the double nearest the exact quantile, and the cuts of
  every size except 2, 4, 8 and 16 were not symmetric about 0 (size 3 had
  `-0.43072729929545756` and `0.43072729929545744`; both are now `0.4307272992954575` in
  magnitude). The cuts are now literals in `saxpy/alphabet.py`, printed by
  `scripts/correct_cuts.py` (mpmath, 60 digits); the package no longer calls `norm.ppf`. No
  word changed in our runs: over ecg0606, 200 CBF and Gun_Point series and 100 random walks
  (w 30, 60, 100 and 128, PAA 2 to 12), none of 13.5 million PAA values falls between an old
  and a new cut of any alphabet. scipy is still required, for `scipy.optimize.direct` in
  `cv_error` and `optimize_parameters`. The alphabet entry below, as first written, said the
  cuts do not change.
- **An alphabet above 20 is rejected up front** — `cuts_for_asize`, and with it every SAX and
  discord function, raises `ValueError: alphabet_size must be <= 20, got 21`; a fractional
  size raises `alphabet_size must be a whole number, got 2.5`. Before, a = 21 gave words until a
  value reached the top bins and then `A wrong idx value supplied.`, HOT-SAX could return a
  discord, and `cuts_for_asize(2.5)` returned three cuts.
- **NaN values are filled in by linear interpolation** — every function that takes a raw
  series now replaces NaN before any other work: `sax_by_chunking`, `sax_via_window` (every
  `sax_type`; a 2-D series one dimension at a time), `find_discords_brute_force`,
  `find_discords_hotsax`, `find_discords_rra`, `series_to_wordbag`, `manyseries_to_wordbag`,
  `train_tfidf`, `classify_series`, `classification_accuracy`, `cv_error` and
  `optimize_parameters` (each training or test series on its own). A NaN run between valid
  values at `i0` and `i1` gets `x[i0] + (x[i1] - x[i0]) * (k - i0) / (i1 - i0)`, evaluated in
  that order in double precision (the rule shared with jmotif-sax and jmotif-R); leading NaN
  take the first valid value and trailing NaN the last. The caller's array is not changed.
  `inf` and `-inf` are rejected (see the entry above). The new
  `saxpy.interpolate_nan(series)` applies the rule on its own.
  - Before, a window that held a NaN had a NaN standard deviation: saxpy 2.1.0 gave it the
    top letter (`sin(k / 4)`, NaN at 30, w 10, PAA 4, a 4: `dddd` for windows 21–30), and
    master, after the zeros change below, gave it the middle letter (`cccc`). Those windows now
    get the words of the filled series (`abcd`, `abcd`, `abdd`, …, `ddba`), and discords,
    word bags and classifications on series with NaN change with them.
  - A series with no valid value raises `ValueError: Cannot interpolate NaN: the series has
    no valid (non-NaN) value.` where 2.1.0 and master returned words (`dddd`, `cccc`), empty
    discord lists, or (RRA in 2.1.0) a discord at distance `inf`. In SAX-VSM one such series
    in the training or test data raises; `cv_error` raises before its `paa > win` early
    return.
  - Series without NaN give the same results, bit for bit: 696 runs of the touched functions
    on random walks, noisy sines, plateaus, tiled patterns, ecg0606 slices, integer lists and
    24 two-class SAX-VSM data sets.
- **No discord is reported below `DISCORD_TOLERANCE` (1e-9)** — brute force and HOT-SAX
  stopped only at a nearest-neighbour distance of exactly 0.0, and RRA only at 0 or below, so
  a pattern that repeats up to rounding error came back as discords. A sine with a period of
  25 points (n = 400, w = 50) gave three brute-force and HOT-SAX discords at 5.7e-14, 3.5e-14
  and 2.8e-14 (2.1.0 and master), and RRA gave a real discord followed by two at 1.1e-15 and
  6.6e-16 (master). All three searches now stop at the first best candidate whose NN
  distance is below `saxpy.DISCORD_TOLERANCE` = 1e-9 (strictly less), return the discords
  found so far, and log one INFO line on the `saxpy.discord` logger. The repeated sine now
  gives no brute-force or HOT-SAX discord and one RRA discord; with a bump added at 200,
  brute force and HOT-SAX return two discords (157 and 207) where they returned three. The
  rule and the constant are shared with jmotif-sax and jmotif-R. Results change only where a search reported a discord below 1e-9: the 696
  runs above, the jmotif-conformance cases pinned by the tests and the README examples do not
  change.
- **An infinite z-normalization threshold is rejected** — `inf` was accepted and no window
  reached it, so every window became zeros on master (`cccc` for any input). 2.1.0 has no
  threshold check; on the tests' series (`np.random.default_rng(7)`, a random walk of 120
  points with a flat stretch at 40:60), `sax_by_chunking(series, 4, 4, inf)` gave `ddaa`.
  Every function that takes `znorm_threshold` now raises
  `ValueError: znorm_threshold must be finite and > 0, got inf` before any work. The threshold
  must be finite and > 0; `-inf` and NaN were already rejected. Every rejected value (0, a
  negative value, NaN, `inf`) now gets this message, the text jmotif-sax and jmotif-R use; the
  entry below, as first written, gave `must be > 0, got 0`, a text no release printed (2.1.0
  checks no threshold: it accepts a negative value, NaN and `inf`, and 0 works until a flat
  window divides by it). That entry also said `inf` stays allowed.
- **The z-normalization threshold must be > 0** — saxpy has never checked the threshold's
  range (since the first `znorm`, 2017). 2.0.0 and 2.1.0 compared the variance with the
  squared threshold, so at 0 (or -0.0) a flat window (SD 0) passed the test and was divided
  by zero: 2.1.0 raised `ZeroDivisionError` in `znorm` and SAX, and 2.0.0 returned NaN from
  `znorm` and gave the window the top letter (20 equal values, PAA 4, a = 4: `dddd`; `cccc` at
  0.01). A negative threshold acted as its absolute value (-0.01 gave `cccc`). A NaN threshold
  failed every test, so every window was centred but not scaled: `0, 1, ..., 19` gave `aadd`
  instead of `abcd`. On master before this change, which compared the SD itself, -0.01 also
  gave `dddd`, and NaN turned every window into zeros (`cccc`). `znorm`, `sax_by_chunking`,
  `sax_via_window` (every `sax_type`), `find_discords_brute_force`, `find_discords_hotsax`,
  `find_discords_rra`, `series_to_wordbag`, `manyseries_to_wordbag`, `train_tfidf`,
  `classify_series`, `classification_accuracy`, `cv_error` and `optimize_parameters` now raise
  `ValueError: znorm_threshold must be finite and > 0, got 0` for 0, a negative value or NaN,
  before any work; `cv_error` raises where it returned 1.0 for `paa > win`. (`inf` was allowed
  here at first, and the message read `must be > 0`; see above.) Code that passed 0 now
  raises; a small positive threshold keeps flat windows at zeros. No call in saxpy, its tests,
  the README or the notebooks passed 0, a negative value or NaN. `tests/test_znorm_threshold.py` calls each function with 0, -0.0,
  -0.01, NaN and now `inf` (rejected) and with 0.01 (accepted).
- **A window below the z-normalization threshold becomes zeros** — since 2019 (4e566ef),
  `znorm` returned the window minus its mean, unscaled, when its standard deviation was below
  `znorm_threshold`, and RRA's span normalization did the same. Flat and near-flat windows then
  took their letters from the sign of rounding error or noise: a constant 7.7 gave `bbbb`
  (a = 4), and 5 + 1e-4 noise gave 14 different words over 51 windows. jmotif-sax returns
  zeros, and saxpy now does too, in `znorm` (1-D and per dimension), `sax_by_chunking`,
  `sax_via_window` (all `sax_type`s), HOT-SAX, brute force and RRA. Such a window gets the
  middle letter (the letter above 0 for an even alphabet). A NaN standard deviation, from a
  NaN or infinite value, also counts as below the threshold, as in jmotif-sax, so those
  windows get the middle letter instead of the top letter (NaN) or a mix (Inf).
- **z-normalization uses jmotif-sax's arithmetic** — since 2.0.0 the standard deviation was
  `sqrt(sum(d**2) / n)` with `d = x - mean`, compared as `var >= threshold**2`, and RRA computed
  its own with NumPy reductions. A constant window at a large offset kept the rounding error of
  the mean as variance: at 8.3e13, 9.3e14 or 6.2e16, ten equal values coded `aaaaa` or `ddddd`
  instead of `ccccc`. saxpy now computes as jmotif-sax `TSProcessor.znorm` does (jMotif/SAX#45,
  merged as e66ecee): sequential sums, `var = (sum(d**2) - sum(d)**2 / n) / n` clamped at 0,
  `sd = sqrt(var)`, zeros unless `sd >= threshold`, else `(x - mean) / sd`. RRA and each
  dimension of a multi-dimensional window use the same function.
- **A one-point window gets the middle letter** — since 2.0.0, `sax_via_window` with
  `win_size == 1` skipped z-normalization in the `"unidim"` and `"independent"` modes and coded
  the raw value. A one-point window has SD 0, so it now becomes 0 and gets the middle letter, as
  in jmotif-sax and jmotif-R: `[3, 2, -1, 0.5, 0.2, 2.5]` with a = 4 gives `c` six times, where
  it gave `d d a c c d`. The `"repeat"` mode keeps its `win_size == 1` skip.
- What these three change:
  - SAX words equal jmotif-sax's on 4,797 flat, near-flat, NaN and Inf windows in 45 settings
    (897 differed before), and on 87,982 windows in 642 further settings; the threshold
    decision equals Java's on 14,580 windows built around the threshold and at large offsets.
    The jmotif-conformance case `sax_via_window_flat` now gives Java's words (windows 6
    and 12 change from `bcc` to `ccc`).
  - Discords change on series with flat stretches. A flat window is the zero vector, at
    distance about √w from every z-normalized window, so discords near flat stretches are
    near-ties at √w that rounding decides. On 60 seeded random walks (n = 300) with a constant
    and a near-flat stretch, at (w, paa, a) = (30, 4, 4) and (20, 5, 6), the discord positions
    change in 53 of 120 brute-force and HOT-SAX runs and in 48, 55 and 38 of 120 RRA runs
    (`"none"`, `"exact"`, `"mindist"`); only the distances change in another 17, 17, 5, 13
    and 3. On 144 plateau runs of jmotif-sax brute force and HOT-SAX, saxpy picks another
    window in 26, each a near-tie within a few ulps of √w.
  - Elsewhere distances can move in the last bit (division by the SD instead of
    multiplication by its inverse): the rw300 seed 23 and 64 conformance discords keep their
    positions. The same walks without flat stretches, the ecg0606 SAX words and discords, the
    CBF and Gun_Point results and the README examples do not change, except the last digits
    of one RRA distance in §6.0.
  - Tests that asserted the old behaviour now assert the new one: `test_znorm` (threshold
    0.5) and the two `win_size == 1` tests in `test_sax_window.py`.
- **RePair substitutes left to right and breaks frequency ties on the first occurrence** —
  saxpy took a digram's occurrences from the right, so an odd run kept the last pair
  (`a a a` gave `a R1`, R1 at token 1), where Java GI keeps the first (`R1 a`, R1 at 0). This
  has been so since the first RePair port (2.0.0). When digrams tied for the highest
  frequency, saxpy took the one queued most recently. It now substitutes left to right, as
  Java GI `NewRepair` does, and among tied digrams takes the one that occurs first in the
  current string. This tie rule is the one chosen for all three ports, and Java GI (GI#35,
  for 2.2.0) and jmotif-R (jmotif-R#54) now use it too; GI 2.1.1 and jmotif-R 1.3.3 break
  ties in hash-table order, and the comparisons with Java below are against GI before GI#35.
  The priority queue is now a heap ordered by (frequency, first occurrence) instead of
  frequency buckets.
  Overlapping pairs still count towards a digram's frequency, as in Java (`a a a` still makes
  a rule used once).
  - On 300 tie-free inputs with 3 or more rules, saxpy now builds Java GI's grammar on all 300
    (rule numbers, expansions, occurrences); before, on 35. On 300 SAX strings of seeded random
    walks, 51 meet no tie, and all 51 now match Java (49 before). Of the 249 with ties, 12
    match; each of the other 237 first differs at a tie where Java takes another digram.
  - Grammars change on most real SAX strings, and RRA results with them. ecg0606
    (paa 4, a 4): the top discord moves from [430, 531) to [431, 532) at w = 100, Java's span;
    at w = 120 it stays [430, 551) and its NN distance goes from 0.048561 to 0.047012; at
    w = 150 it moves from [1283, 1458) to [2042, 2199) (Java [2042, 2198)); at w = 150, paa 7
    from [1006, 1175) to [1010, 1175) (Java [1008, 1175)). At w = 150 the SAX strings equal
    Java's and the grammars first differ at a frequency tie, which GI 2.1.1 breaks in hash
    order. The README RRA example (paa 3, a 3) now gives [430, 531)
    first and [311, 418) second, where it gave [1722, 1870) and [430, 531). jmotif-conformance
    `rra_rw300_seed152_exact_tail` moves from [262, 300) to [268, 300), jmotif-R's span:
    `abcd accd` (first at token 38) and `aacd abcd` (first at 42) tie at frequency 4, and the
    first now wins. On 60 seeded random walks (n = 300, seeds 5000–5059; (w, paa, a) =
    (30, 4, 4), (10, 5, 6), (20, 6, 8); two discords), the discord spans change in 113 of 180
    runs with `"none"`, 67 with `"exact"` and 20 with `"mindist"`, and only the NN distances in
    another 14, 15 and 1. Left-to-right substitution alone accounts for 101, 17 and 5 of the
    span changes. Every Python result in jmotif-conformance keeps its pass or expected-failure
    status. RePair build time is unchanged (0.18 s for the 35,040-point dutch_power string).
- **Brute force stops at NN distance 0** (now below 1e-9, see `DISCORD_TOLERANCE` above) — since the first brute-force search (2017),
  `find_discords_brute_force` went on when the best remaining nearest-neighbour distance was
  0.0 and reported windows with an exact repeat as discords. Now that flat windows z-normalize
  to zeros (above), every flat window has such a repeat: on two plateaus at 5 and 2 with 1e-4
  noise (w = 10, 3 discords) brute force returned 32, then 0 and 10 at distance 0.0. It now
  stops there, as jmotif-sax brute force does and as HOT-SAX and RRA already did, so it can
  return fewer discords than asked for, or none. That series gives [32], as jmotif-sax at
  commit e66ecee does in brute force and HOT-SAX (3.16227766016838), and 15 copies of one
  20-point pattern give [] where they gave window 0. Results change only where brute force
  reported a 0.0 discord; the 144 plateau runs (24 walks, three settings), the
  jmotif-conformance cases and the README examples give the same results as before.
  README §4.0 says so.
  `test_tie_break_prefers_lowest_index` expected window 0 at 0.0 on the repeated pattern; it
  now checks the tie-break on two bumps whose windows 109 and 209 tie exactly.
- **Discord distances are summed left to right, as in jmotif-sax** — HOT-SAX (since the first
  release) and brute force and RRA (since 2.0.0) summed the squared differences with NumPy's
  pairwise `np.sum` or BLAS `np.dot`. jmotif-sax `EuclideanDistance` and HOT-SAX, and GrammarViz
  RRA, add them one at a time in order and then take the square root. The two orders round
  differently in the last bit, and when several windows have NN distances within one ulp the
  discord can move: on the issue #32 series (`np.tile` of 20 random values, a bump at 150) saxpy
  returned window 141 and jmotif-sax 143. saxpy now sums left to right everywhere
  (`saxpy.distance.euclidean`, and the new `squared_distances` and `squared_distances_t`), so
  brute-force and HOT-SAX distances have the bits of jmotif-sax at commit e66ecee. A
  multi-dimensional window is summed time point by time point, dimensions in order; jmotif-sax
  has no multi-dimensional discord search to follow.
  - On 543 runs (181 seeded random walks, tiled patterns with bumps and walks with plateaus;
    (w, paa, a) = (20, 4, 4), (30, 5, 5), (50, 4, 6); three discords), brute force and HOT-SAX
    each now give jmotif-sax's positions and bit-equal distances on all 1,433 discords Java
    reports. Before, the positions matched on 1,370 and the distances on 950; the walks kept
    every position; the 63 moved discords were on the tiled, plateau and issue #32 series.
  - Distances change in the last bit or two; discord positions change only at such near-ties.
    The README examples keep their positions; three distances change in the last digit
    (HOT-SAX 430: 5.2790800061718395, brute force 219: 5.563692399101612, RRA 430:
    0.05258209490111305), and the first two now equal jmotif-sax's. Five jmotif-conformance
    discord cases report a distance one ulp away and keep their positions and their pass
    status (`rw300_seed64` now equals its golden value exactly). On the 543 runs RRA spans change in 5 with
    `"none"` (plateau near-ties) and 0 with `"exact"` and `"mindist"`; only the distances
    change in 201, 167 and 135.
  - Speed (search time, README settings): brute force is faster on long series, where it now
    adds one row of all windows per step instead of summing each window (0.55× at
    n = 35,040, 0.63× at 21,600, 0.88× at 5,400, but 1.34× at 2,299). HOT-SAX takes
    1.02–1.36× and RRA 1.09–1.21× as long, since a sequential sum is slower than `np.sum` or
    `np.dot`. Peak memory is unchanged. The README performance tables show the new times; their
    RRA distance calls, stale since the RePair change above, are measured again.

### Fixed
- **`cuts_for_asize` returns a new array** — since 2.0.0 it returned its cached array, so a
  caller's change reached every later conversion in the process: after
  `cuts_for_asize(4)[1] = 99.0`, alphabet 4 used the cuts `[-inf, 99, 0, 0.674]`.
- **HOT-SAX logs when every nearest-neighbour distance is 0** — on a constant or exactly
  repeating series HOT-SAX returned `[]` with no log line, where brute force and RRA log one
  (`DISCORD_TOLERANCE` entry above). Its best-so-far distance started at 0.0, so a window at
  distance 0.0 was never recorded. It now starts at -1.0, as brute force does, and the search
  visits the same windows. `find_best_discord_hotsax` returns `(position, 0.0)` in that case
  instead of `(-1, 0.0)`, and `(-1, -1.0)` instead of `(-1, 0.0)` when no window has a
  neighbour.
- **Brute force and HOT-SAX log when no window has a neighbour** — when every remaining
  window's exclusion zone covers every other start (w 40 on 60 points), both returned the
  discords found so far, often `[]`, with no log line. They now log one INFO line,
  `HOT-SAX: stopped after 0 of 2 discords: no remaining candidate has a neighbour outside its
  exclusion zone`, as they do at the tolerance stop.
- **RRA logs when no candidate has a neighbour** — when no remaining candidate interval has
  a neighbour outside its exclusion zone, RRA returned the discords found so far without a
  word; it now logs the same INFO line as brute force and HOT-SAX. With `"mindist"`, a walk
  whose words have no repeated digram gets no grammar rule, and its one interval, the
  uncovered run over the whole series, has no neighbour: RRA returns `[]`.
- **RRA compares zero-coverage runs at their own spans** — since 2.0.0, RRA stored each
  uncovered run (rule `-1`) as series positions but read it back through the SAX token index.
  With `nr_strategy="exact"` or `"mindist"` the lookup raised `IndexError` (25 and 31 of 60
  seeded random walks, n = 300, w = 30) or compared unrelated spans. With `"none"` it compared
  a neighbouring run (s, e) as (s, e + win_size). RRA now compares the stored span, as
  GrammarViz does. Results change whenever a series has two or more uncovered runs.
- **RRA keeps an uncovered run at the end of the series** — since 2.0.0, a run that reached
  the last point was never closed, so it was never a candidate; a run at the start was. RRA
  now closes it, as GrammarViz `getZeroIntervals` does, and such a run can be the top discord.
  As at the start and in the middle, a run shorter than `max(2, paa_size)` points is dropped
  (GrammarViz `filterZeroIntervalsForAnomalySearch` / `minUncoveredGapLength`).
- **RRA reports only finite, positive NN distances** — since 2.0.0, a candidate whose
  exclusion zone covered the start of every other candidate kept NN distance `inf` and won
  (102 of 480 short random walks: n = 30, 34, …, 90; seeds 0–9; (w, paa, a) = (10, 3, 3),
  (20, 4, 4), (15, 5, 6); num_discords = 3). RRA now skips it: no `inf` discord appears in any
  sampling tried after the fix. RRA also stops when the best remaining NN distance is exactly
  0 (an exact repeat), as GrammarViz does. `find_discords_rra` may therefore return fewer
  discords than before, or none.
- Together these three change RRA results on seeded random walks (n = 300, seeds 5000–5059,
  (w, paa, a) = (30, 4, 4), (10, 5, 6), (20, 6, 8), num_discords = 2). Of 180 runs per
  strategy, the discord spans change in 70 with `"none"`, 71 with `"exact"` and 24 with
  `"mindist"`, and only the NN distances change in 33, 28 and 9. Another 33 runs with
  `"exact"` and 58 with `"mindist"` raised `IndexError` before and now return discords.
  The ecg0606 results pinned by the tests and by jmotif-conformance (w = 100, 120 and 150) do
  not change: that series has no uncovered run at those settings.
- **HOT-SAX and brute-force discords on multi-dimensional input** — the vectorized distance
  summed over time only, leaving one distance per dimension, and the search kept the smallest
  of them. HOT-SAX has done this since 2.1.0 (the blocked random scan), so the 2.1.0 claim
  that discords and NN distances were unchanged did not hold for 2-D input;
  `find_discords_brute_force` has done it since 2.0.0. Both now take the Euclidean distance
  over the whole window. On a 150 × 2 random walk (w = 20) the discords move from
  (106, 4.117), (25, 3.624) to (106, 7.535), (8, 6.827), the answer of an exhaustive search.
  1-D results are unchanged.

### Documentation
- **README** — the RRA section said early abandoning makes `nn_distance` depend on the search
  order; a candidate is abandoned only once a neighbour is closer than the best discord so far,
  so the reported distances are exact and do not depend on `random_state`. The NaN paragraph
  said every SAX function imputes; it now names the functions that do and says `znorm`, `paa`
  and `ts_to_string` do not. Links to LICENSE, CHANGELOG.md and the benchmark script are
  absolute, so they work in the PyPI description.
- **sdist `.gitignore`** — a comment in `pyproject.toml` said `exclude = [".gitignore"]` keeps
  the file out of the sdist; Hatchling adds the root `.gitignore` to every sdist regardless.
  The setting is gone and the comment says so.
- **RePair tie order in the docs** — the `saxpy/repair.py` module docstring, README §5.0, the
  `tests/test_repair.py` docstring and the RePair entry above as first written said Java GI and
  jmotif-R break frequency ties in hash order. On 2026-12-04, minutes before saxpy's change,
  GI#35 changed GI's tie rule to first occurrence (GI already substituted left to right) and
  jmotif-R#54 changed both; only GI 2.1.1 and jmotif-R 1.3.3 and earlier use hash order. All
  four texts now say so.
- **`span_cache_mb` table (README §6.0)** — re-measured in one run by the new
  `benchmarks/span_budget.py`, which also checks that every budget finds the same discords and
  can rewrite the table (`--update-readme`). The old "0 (off)" row came from an earlier
  measurement (220 s on dutch_power; 176.7 s in the same run as the other rows).
- **Benchmark scripts published** — `benchmarks/discord_bench.py` and `benchmarks/span_budget.py`
  are now in the repository, so the README's performance tables can be regenerated. The PyPI
  sdist still leaves `benchmarks/` out. As first committed, `discord_bench.py` stopped at the
  first HOT-SAX run with `RuntimeError: saxpy.hotsax changed shape`: it looked for HOT-SAX's
  return line as it was before 2.1.0, which wraps the distance in `float()`. It now looks for
  the current line.
- **README snippets run on their own** — four snippets needed names from earlier blocks; each
  now has its own imports and data loading.
- **`"repeat"` mode and one-point windows** — a comment in `sax_via_window` now says why
  `"repeat"` keeps the raw values of a one-point window: zeroing them would give k-means
  identical vectors.
- **README corrections** — "What's new" said 2.1.0's HOT-SAX gives identical results; that
  holds for 1-D input only, and the line now gives the 2-D example. The alignment section said
  jmotif-R substitutes RePair occurrences right to left; that is jmotif-R 1.3.3, and jmotif-R
  master substitutes left to right since jmotif-R#54. The performance tables are measured
  again: their RRA distance calls were those of the code before the RRA exclusion change
  above (ecg0606: 36,141, now 37,379), and the SAX-VSM times dated from 2.0.0 (8.6 s and
  86.0 s; now 2.9 s and 32.1 s). "jmotif-sax master (e66ecee)" now reads "jmotif-sax at commit
  e66ecee" here, in the README and in the tests, since jmotif-sax master has moved on.
- **Corrections to the entries above** — as first written: the seed entry said brute force and
  RRA rejected a Generator since 2.0.0, which held only on Python 3.11 and later; the strategy
  entry dated the silent "no reduction" to 2.0.0, but it dates from the first release
  (`git log -S"'exact' == nr_strategy"`: 7bbec70, 2017; 1.0.1.dev167 kept all 190 windows for
  `"EXACT"`); the RRA exclusion entry gave "0.51 s instead of 0.55 s", a speed-up, for more
  work, timed an unnamed 6,897-point series, and counted "4 of 120 walks" on a set it did not
  name; the cosine entry's `PYTHONHASHSEED=3` example did not reproduce; the two threshold
  entries described master before the change, not 2.1.0; the `win_size` entry gave one NumPy
  message for every over-long window and described master, not 2.1.0; the overflow entry said
  only a gap between values far apart overflows; and the flat-window line named window 6 but
  not window 12.
- **Notebook checkpoints untracked** — three `jupyter/.ipynb_checkpoints/` files were still in
  the repository, although `.gitignore` lists them; they are removed from the index.

### Tests
- **Mutants on result-deciding lines** — of the 22 mutants an audit ran, 9 survived the suite.
  New tests kill all nine: the strict 1e-9 boundary, `cv_error`'s all-tie miss,
  `optimize_parameters`' smallest-window pick, the k-fold seed, a NaN only at the first point,
  RRA's exclusion zone (both ends) and RRA's tie rule, and HOT-SAX abandoning only on a
  strictly smaller distance. Two more mutants change nothing a test can see and still pass
  (RRA's candidate order; `train_tfidf` imputing before `manyseries_to_wordbag` imputes again).
- **Every z-normalization path is checked against jmotif-sax's arithmetic** —
  `test_every_znorm_path_uses_the_java_arithmetic` compares `znorm`, RRA's span normalization
  and one column of a 2-D window, byte for byte, with a Java-style loop on four windows found
  by mutation testing. The suite let three changes through: RRA's span normalization reverted
  to NumPy reductions, `var ** 0.5` for `math.sqrt`, and NumPy mean and SD per column of a
  multi-dimensional window. Each now fails 1 to 3 of the new cases.
- **Two tier-B RRA pins hold exactly again** — after the RePair and z-normalization changes
  above, the ecg0606 NN distances at w = 100 and w = 120 differed from their pins in the last
  bit and passed only through the 1e-12 tolerance. The pins now hold the current values
  (0.052737154374302236 and 0.04701224418235895) and compare them with `==`, which passes on
  every CI job (Linux and Windows, Python 3.10 to 3.13; macOS, 3.10 and 3.13); as first
  written they kept `abs=1e-12`, so a last-bit change still passed. The spans do not change.
  Every other tolerance on a pinned result now has a comment saying why it is there.

## [2.1.0] — 2026-12-03

### Performance
- **HOT-SAX** — the random-phase nearest-neighbour scan computes distances in growing blocks, one
  NumPy call each, and stops exactly where the one-call-per-neighbour loop stopped. Discords,
  NN distances and distance-call counts are unchanged for every `random_state`; the search is
  1.4--3.8× faster on the README datasets (5.2× on the search phase at n = 35,040).
- **RRA** — each `find_discords_rra` call caches the z-normalized (and, where needed,
  PAA-reduced) span for every (start, end, target length) it compares. RRA compared the same
  few thousand spans hundreds of thousands of times and redid the Python-level PAA on every
  call. The cache performs the same arithmetic in the same order, so discords, NN distances and
  distance-call counts are bit-identical; the search is 6.6--8.8× faster on the README
  datasets. The cache raises RRA's peak memory, for example from 15 MiB to 116 MiB at
  n = 35,040.

### Added
- **`find_discords_rra(..., span_cache_mb=256)`** — the memory budget, in MiB, for the RRA span
  cache. When it fills, further spans are computed on every call. `0` disables the cache and
  `None` removes the cap. Results are identical for every setting. The cache needs about
  2.5–3 KiB per series point, so the default covers series up to roughly 85,000 points at full
  speed and bounds memory beyond that. The README lists times for several budgets.

### Fixed
- **HOT-SAX** returns plain Python `float` distances again. The blocked scan made some
  distances `float` and others `np.float64`, depending on which loop found the nearest
  neighbour; the values were the same.

### Changed
- README **Getting started** — venv-first PyPI install (PEP 668), quick start with expected
  output, import cheat sheet (`znorm` / `paa` submodule note).
- README **Algorithm performance** — re-measured on the 5950X; adds a distance-call table, splits
  discord-search wall-clock from its setup, and explains why wall-clock is the wrong yardstick for
  comparing the algorithms in a Python implementation.

## [2.0.1] — 2026-07-23

User-facing packaging and onboarding improvements (no algorithm changes).

### Added
- **Bundled `ecg0606_1.csv`** in the wheel (`from saxpy import ecg0606_path`).
- **Top-level exports** — stable API re-exported from `import saxpy`.
- README **Quick start** and import map for pip-installed users.
- **Tier-B RRA conformance tests** — ecg0606 region and NN-distance pins (w100/w120/w150).

### Changed
- PyPI **Documentation** URL now points at the saxpy README.

### Fixed
- Univariate z-normalization and PAA use left-to-right sequential summation again, as
  jmotif-R (`_paa2`, `_znorm`) and Java (`TSProcessor.paa`, `TSProcessor.znorm`) do. The
  NumPy pairwise reductions adopted earlier in 2.x could flip the symbol of a PAA segment
  mean near zero (e.g. ecg0606 at index 87, `w=100, paa=4, alphabet=4`).

## [2.0.0] — 2026-06-29

First modern PyPI release. (The only artifact previously on PyPI was the legacy
`1.0.1.dev167` pbr snapshot; 2.0.0 supersedes it.) This release modernizes the
build, adds a grammar layer and a SAX-VSM classifier, and aligns results with the
sibling jMotif implementations (R and Java).

### Added
- **SAX-VSM time-series classification.** A classifier layer in `saxpy.saxvsm`
  (`load_ucr_data`, `train_tfidf`, `classify_series`, `classification_accuracy`)
  built on the existing word-bag / TF·IDF primitives. Verified accuracy 1.0 on the
  Cylinder-Bell-Funnel demo set.
- **DIRECT cross-validation parameter optimizer** (`saxpy.saxvsm_optimize`):
  `optimize_parameters` selects window / PAA / alphabet by minimizing leave-out CV
  error on the training set via `scipy.optimize.direct` (mirrors the jmotif-R and
  Java DiRect recipes). Deterministic with `random_state`; `cv_error` exposes the
  objective.
- **Configurable TF·IDF weighting.** `bags_to_tfidf(tf_scheme=...)` — `"log1p"`
  (default, `ln(1 + tf)`) or `"smart"` (`1 + ln(tf)`).
- **Grammar layer.** RePair grammar inference (`saxpy.repair.str_to_repair_grammar`)
  and RRA variable-length discord discovery (`saxpy.rra.find_discords_rra`), ported
  from the C++/Java implementations.
- **Reproducibility.** Optional `random_state` for HOT-SAX, brute-force, and RRA
  discord search, so results are reproducible across runs and across the
  Python / R / Java implementations.
- `cosine_distance` — correctly-named accessor for the per-class cosine distance.

### Changed
- **Cross-implementation alignment.** The TF·IDF weighting is standardized to
  `log1p` (`ln(1 + tf) · ln(N / df)`) across saxpy, jmotif-R, and the Java
  `sax-vsm_classic`; SAX-VSM is verified 3-way identical on CBF (900/900).
- **RRA discord search**: skip degenerate sub-`paa_size` zero-coverage intervals;
  order candidates by rule frequency (matches GrammarViz).
- **Packaging & tooling**: migrated from pbr to Hatchling, adopted `uv` +
  `pyproject.toml`, ruff + mypy gates, and a 3.10/3.11/3.12 × linux/macOS/windows CI
  matrix. The version is single-sourced from `pyproject.toml`.
- **Minimum Python is now 3.10.**

### Performance
- Brute-force discord search: vectorized the nearest-neighbour distance (one
  numpy pass per candidate instead of a per-neighbour pure-Python early-abandon
  loop), ~90× faster on a full ECG series with identical discords. It now
  computes every candidate's exact NN, so it no longer depends on visit order
  (`random_state` is retained but inert).
- RePair: bucketed (count-indexed) priority queue (Larsson–Moffat), ~2.8× faster on
  the Python side.
- RRA: cached reference z-norm + lightweight 1-D z-norm (~3–6× faster).
- PAA: vectorized (`reshape` / `repeat`-and-mean).

### Fixed
- Adversarial-audit hardening across the SAX / discord / VSM core (divide-by-zero
  guards, on-breakpoint symbol canonicalization, PAA boundary and up-sampling
  validation, deterministic lowest-index discord tie-break, and more).
- RRA `_paa2` float-boundary correctness, and z-normalized discord distance to match
  HOT-SAX / the paper.
- Packaging hygiene: an explicit sdist allowlist, so the published source
  distribution ships only the package and user-facing docs (no dev/internal files
  or test datasets).

### Deprecated
- `cosine_similarity` is a misnomer — it returns cosine *distance* (`1 - cosine`),
  not similarity. It is kept as an alias for `cosine_distance` and may be removed in
  a future release.

### Docs
- README rewritten as the user-facing tutorial: runnable examples across the full
  stack, a SAX-VSM section, the cross-implementation alignment notes, and algorithm
  performance tables.
