# Changelog

All notable changes to saxpy are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.6.0] — 2027-01-02

### Results change
- **SAX-VSM computes the cosine and picks the class as sax-vsm_classic (the Java reference)
  and jmotif-R do.** The cosine is the dot product divided by the product of the two vector
  lengths; 2.5.0 divided by the square root of the product of their squares. `classify_series`,
  `classify_manyseries`, `classification_accuracy` and `cv_error` compare the cosines; 2.5.0
  compared the distances `1 - cosine`, which can round two unequal cosines to one value. Values
  of `cosine_measure` and `cosine_distance` can differ from 2.5.0 by a few units in the last
  place of the cosine (up to 3.3e-16 on CBF and seeded random walks). A label can change only
  where classes tie or nearly tie: the first of the largest cosines wins, and a series is
  `None`, a miss, only when every class has the same cosine (2.5.0 also gave `None` when every
  class had the same distance).
- **A NumPy threshold narrower than `float64` (`np.float32`, `np.float16`, or a 0-d array of
  one) under NumPy 2.x:** `sax_via_window`, the functions built on it, `sax_by_chunking` and the
  three discord searches (`find_discords_hotsax`, `find_discords_brute_force`,
  `find_discords_rra`) convert the threshold with `float()` after checking it. A window, span
  or series whose standard deviation lies within that type's rounding below the threshold
  (0.0099999995 against `np.float32(0.01)`) was normalized in 2.5.0 and is now flat, as it is
  under NumPy 1.x (see Performance).
- **SAX-REPEAT (`sax_via_window(..., sax_type="repeat")`): the k-means cluster with the
  lexicographically smallest centroid, first coordinate first, gets the letter `a`, the next
  `b`, and so on.** Earlier releases used the inverse of that ranking. A word can therefore
  change by a permutation of its letters; with an alphabet of 2 it never does. Which windows
  share a word does not change, so `"exact"` keeps the windows it kept, and HOT-SAX with
  `sax_type="repeat"` finds the same discords. The other modes do not change (#66).
- **`cv_error` scores 1.0 for a window longer than the shortest training series,** a window that
  `train_tfidf` and `classification_accuracy` now reject. Equal-length series score as before.
  With NumPy 1.24 and later, 2.5.0 raised on series of different lengths (see Fixes). With
  older NumPy it counted only the short series as misses, so `optimize_parameters` could pick
  a window longer than the shortest series and `train_tfidf` skipped the short series. If
  every window sampled is that long, the search now returns one with `cv_error` 1.0 (#67, #68).
- **`load_ucr_data` preserves empty or whitespace-only fields between commas as NaN.** They used
  to disappear, shifting later samples to the left. For `a,1,,3` the reader returns
  `[1.0, NaN, 3.0]`, which SAX-VSM fills to `[1.0, 2.0, 3.0]` before conversion to SAX words.
  Words and classifications can change. One trailing comma ends the row. Each additional trailing
  comma adds one missing sample, so `a,1,2,3,,,,` ends in three NaNs. Whitespace-separated rows
  read as before.
- **`read_ucr_data` now uses `load_ucr_data` and still returns each series as a list of floats.**
  The replacement returns NumPy arrays. Classes can merge or split. The three labels `01`, `1.0`
  and `1e0` now share the key `"1"`. The two labels `1.5e+0` and `1.9e+0` used to share that key
  and now stay distinct. Blank lines are skipped, commas separate fields and empty samples between
  commas become NaNs.

### Added
- **`series_to_grammar(series, win_size, paa_size=3, alphabet_size=3, nr_strategy="none",
  znorm_threshold=0.01, grammar="repair")`**, exported from `saxpy` and `saxpy.rra`, infers a
  RePair or Sequitur grammar from a 1-D time series. It fills the `spans` of each non-R0
  `GrammarRule` with `(start, end)` pairs of Python `int`, one per entry of `intervals` (0-based,
  `start` inclusive, `end` exclusive). Under numerosity reduction the spans follow the run-end
  span rule of `find_discords_rra`. R0 has `spans == []`. `GrammarRule` gains the `spans` field,
  which stays empty in the output of `str_to_repair_grammar` and `str_to_sequitur_grammar`.
  `find_discords_rra` builds its grammar and spans with the same code; its results and
  zero-coverage stretches (`rule_id == -1`) do not change.
- **`classify_manyseries(series_list, tfidf, win_size, paa_size, ...)` returns the predicted
  labels of many series in order.** It computes the model's class sums once per call (and also
  accepts a prepared model from `prepare_tfidf`) and returns a `list` with `None` where every
  class ties. The result equals `[classify_series(s, tfidf, ...) for s in series_list]`;
  `znorm_threshold` is checked before the first series. On the CBF test set with a plain
  model it takes 160 ms, against 1,310 ms for a loop over `classify_series` (-87.8%); with a
  prepared model the two take the same time (158 ms).
- **`prepare_tfidf(tfidf)` returns a prepared model** that the SAX-VSM functions reading a model
  take in place of the `dict` (see Performance).
- **`check_bag(bag)` and `check_tfidf(tfidf)` check words and counts on request and return their
  argument.** In a bag or a TF\*IDF model (`{"classes": [...], "vectors": {word: [one weight per
  class]}}`) a word is a non-empty ASCII `str`, and a count in a bag is a non-negative `int`;
  both are the built-in types, so `np.str_`, `bool` and `np.int64` are refused. `check_tfidf`
  checks only the words of `tfidf["vectors"]`. Both return their argument (so
  `tfidf = check_tfidf(json.load(f))` works) and raise `ValueError` naming the first bad item:
  `check_bag` checks all words before any count, so it names the first bad word, or the first
  bad count when the words pass. The SAX-VSM functions do not check this; jmotif-R has
  `check_tfidf()` for the same purpose. On a bag of 100,000 words `check_bag` takes 3.76 ms, and
  on a model of 100,000 words `check_tfidf` takes 1.91 ms.
- **`class_for_bag(distance_dict)` is exported from `saxpy`.** It was only in `saxpy.saxvsm`. It
  returns the label with the smallest distance (the first in the mapping's order on ties) and
  raises `ValueError` on an empty mapping.

### Now an error
- **`str_to_repair_grammar` raises `ValueError` for a token reserved for rule names, and can break
  callers that pass such tokens:** a token that contains `R`, `$` or a backslash, or is an
  integer of 100000 or more, as jmotif-gi (`GIUtils.checkTokens`) and `str_to_sequitur_grammar`
  reject. The error is raised before any inference; its message names the token and its
  position, counted from 0. RePair read a token such as `R1` as the rule R1: on `a b a b R1 R1` it
  built a rule `R1 R1` whose occurrence 0 covered four tokens but reported the interval `(0, 1)`,
  and R0 no longer expanded to the input. SAX words are lower-case letters, so
  `find_discords_rra` is not affected (#61).
- **`sax_via_window` raises `ValueError: win_size cannot exceed the series length.`** for an
  integer `win_size` above the series length (its first dimension), an empty series included,
  as RRA and HOT-SAX do. It returned `{}`. `series_to_wordbag` and `classify_series` now raise
  too, and so do `manyseries_to_wordbag`, `train_tfidf` and `classification_accuracy` for a set
  that holds any series shorter than the window. In 2.5.0 they skipped such a series in training
  and counted it as a miss in accuracy, and when every series was shorter they gave empty TF-IDF
  vectors, accuracy 0.0 and `None` predictions. An input that raised in 2.5.0 raises the same
  error, with these exceptions: a window that is not an integer keeps its `TypeError` but not
  always the text; a boolean window (see the next entry); an over-length SAX-REPEAT window raised
  "alphabet_size=N exceeds the 0 multi-dimensional SAX vectors available to cluster"; and for an
  unsigned NumPy window above the series length 2.5.0 raised another error, returned `{}` or
  wrong words, or did not return, depending on the NumPy version and arguments (for example,
  `np.uint64(40)` on 31 points with PAA 3 raised `TypeError` at NumPy 1.22.0 and a PAA segment
  size error at 2.5.5). A NumPy integer window within the series length no longer raises (see
  Fixes). `cv_error` scores an over-length window 1.0 (see Results change) instead of stopping
  DIRECT (#67).
- **`sax_via_window` raises `ValueError: win_size must be a positive integer.`** for a boolean
  `win_size` (`True`, `False`, `np.True_`, `np.False_`, or a 0-d boolean array), the message RRA
  and HOT-SAX give; `series_to_wordbag`, `manyseries_to_wordbag`, `train_tfidf`,
  `classification_accuracy` and `classify_series` raise through it. The check follows the
  function's other argument checks and precedes the errors that 2.5.0 raised later, in its loop
  over the windows (`True` with `paa_size=0` raised `PAA segment size must be a positive
  integer.`). In 2.5.0 `True` ran as a window of 1 (`sax_via_window(np.arange(5.0), True, 1)`
  returned `{'b': [0]}`, and `{}` on an empty series), while `False` raised `PAA size cannot be
  greater than the window size.` for `paa_size=1` (unchanged), `Cannot z-normalize an empty
  series.` for `paa_size=0`, or returned empty words in `"energy"` mode
  (`{'': [0, 1, 2, 3, 4, 5]}` on 5 points).
- **`sax_via_window` raises the same `ValueError` for an integer `win_size` below 1.** With
  `sax_type="energy"` and a `paa_size` from 1 to the number of dimensions, 2.5.0 returned words
  for such a window: `sax_via_window(np.zeros((5, 3)), 0, 2, sax_type="energy")` gave
  `{'': [0, 1, 2, 3, 4, 5]}`. The other three types already raised; in them a window below
  `paa_size` keeps its error (`PAA size cannot be greater than the window size.`). A call that
  2.5.0 refused only inside the loop over the windows now gets the new error:
  `sax_via_window(np.arange(5.0), 0, 0)` raised `Cannot z-normalize an empty series.`, and
  `sax_via_window(np.arange(5.0), -1, -1)` raised `PAA segment size must be a positive
  integer.`
- **`early_abandoned_euclidean` rejects inputs of different lengths and a negative or NaN
  `upper_limit`.** A negative cutoff squared to a positive bound, a NaN cutoff never abandoned,
  and inputs of different lengths were cut to the first one's length or raised `IndexError`.
  No saxpy search calls it (#69).
- **`find_discords_rra` rejects `span_cache_mb=float("nan")`** with the message it gives for a
  negative value. NaN passed the `< 0` check and turned the span cache off (#69).
- **`load_ucr_data` raises `ValueError` for an empty label on a row with samples.** The message
  gives the file and line number. For `,1,2` the reader used to take `1` as the label and return
  just `[2.0]`. Rows containing only commas and whitespace are still skipped.
- **`read_ucr_data` raises `ValueError` for a nonfinite numeric label or a missing label on a row
  with samples.** The message names the file and line.
- **`str_to_repair_grammar` and `str_to_sequitur_grammar` raise `ValueError` for a leading,
  trailing or repeated space.** Use one space between tokens. The space error counts characters
  from 0, pointing to the second space of a pair, whereas the reserved-token error counts tokens
  from 0. Both functions check spaces before reserved tokens. The empty string is valid. Tabs and
  newlines stay in their token. In 2.5.0 both functions counted six tokens in `"a  b a  b"`,
  including two empty tokens: RePair gave R0 `"R2 R2"`, R1 `"a "` and R2 `"R1 b"`, Sequitur gave
  R0 `"R1 R1"` and R1 `"a  b"`, and both now report the space at position 2.
- **`sax_via_window` raises `TypeError: only 0-dimensional arrays can be converted to Python
  scalars` under NumPy 2.4, 2.5 and 2.6 for a `znorm_threshold` given as a one-element array**
  (`np.array([0.01])`, as `np.percentile(v, [5])` returns), and so do the functions built on it:
  `series_to_wordbag`, `manyseries_to_wordbag`, `train_tfidf`, `classify_series`,
  `classify_manyseries`, `classification_accuracy`, `cv_error`, `optimize_parameters`,
  `find_discords_hotsax`, `find_discords_rra` and `series_to_grammar`. `find_discords_brute_force`
  and `sax_by_chunking` raise it too. 2.5.0 accepted such an array; `classify_manyseries` and
  `series_to_grammar` are new in this release. Pass a number, for example
  `float(np.percentile(np.abs(v), 5))`. Under NumPy 1.22, 1.26 and 2.1 to 2.3 these functions accept
  the array (NumPy warns with a `DeprecationWarning` at all of these but 1.22); with a `float32`
  array, a window within float32 rounding below it is now flat where 2.5.0 normalized it, at each of
  these versions. `znorm` still accepts the array, under NumPy 2.4 to 2.6 as well.

### Deprecated
- **`saxpy.util.read_ucr_data` emits a `DeprecationWarning`** and will be removed in a later
  release. Use `saxpy.saxvsm.load_ucr_data`.

### Fixes
- **A `win_size` of a NumPy integer type, or a 0-d integer array, gives the results of the
  Python `int` of the same value** in `find_discords_brute_force`, `find_discords_hotsax`,
  `find_discords_rra`, `sax_via_window` and the SAX-VSM functions that call it. Under NumPy 2.x
  an unsigned window wrapped in a subtraction, and the three searches could return other discords
  with only a `RuntimeWarning`; narrow types raised `OverflowError`. Under NumPy 1.x `np.uint64`
  raised a `TypeError` about `numpy.float64`. `find_discords_rra` returned `end` and `length` as
  NumPy scalars. The three searches refused a 0-d integer array (`win_size must be a positive
  integer.`) (#82).
- **`str_to_repair_grammar` and `str_to_sequitur_grammar` give R0 the interval `(0, 0)` for the
  empty string `""`,** where 2.5.0 gave `(0, 1)`. A non-empty string of tokens separated by single
  spaces, with no leading or trailing space, gives the grammar of 2.5.0 (#64, #69).
- **`cv_error` and `optimize_parameters` accept training series of different lengths,** as
  `train_tfidf` and `classify_series` do. `cv_error` stacked them with `np.asarray`, which raised
  `ValueError` with NumPy 1.24 and later, and built an object array with a warning before (#68).
- **`manyseries_to_wordbag`, `train_tfidf`, `classification_accuracy` and `cv_error` accept
  one-point series** (window 1, PAA 1), as `series_to_wordbag` does. `np.squeeze` turned such a
  series into a 0-D array, and `sax_via_window` raised `IndexError` (#69).

### Performance
- **`cv_error` and `optimize_parameters` no longer test the type and range of every weight in
  the models they build themselves.** On the CBF training set (30 series) `cv_error` with window
  60, PAA 8 and alphabet 6 takes 81.5 ms, down from 94.4 ms (-13.7%), and `optimize_parameters`
  with `max_iter=10` takes 1,130 ms, down from 1,300 ms (-13.2%).
- **`prepare_tfidf(tfidf)` computes a model's class sums once and returns an opaque prepared
  model for the SAX-VSM functions.** `cosine_distance` and `classify_series` compute class sums
  from the whole model on every call; given the prepared model in place of `tfidf` they do not.
  On the CBF test set (900 series; window 60, PAA 8, alphabet 6) with a prepared model,
  `cosine_distance` over the bags of the series takes 16.5 ms, down from 1,180 ms (-98.6%), and
  `classify_series` over the series takes 155 ms, down from 1,300 ms (-88.1%); preparing a model
  of 100,000 words takes 81.0 ms.
  `cosine_similarity`, `classify_manyseries`, `classification_accuracy`, `tfidf_to_vector` and
  `check_tfidf` take the prepared model too, and every result is that of the `dict`. The prepared
  object cannot be indexed or written as JSON (keep the `dict` for saving), a later change to the
  `dict` does not reach it, and a model that cannot be prepared raises `ValueError`.
- **A `znorm_threshold` that is not a `float` no longer sends `sax_via_window` to the
  window-by-window code.** The threshold is converted with `float()` once, after it is checked,
  so `np.float32(0.01)` or `1` is converted with all windows together. On a series of 100,000
  points (window 100, PAA 4, alphabet 4) with `znorm_threshold=np.float32(0.01)`,
  `sax_via_window` takes 123 ms, down from 1,950 ms (-93.7%); with a `float` threshold it takes
  123 ms against 122 ms before (+0.3%). The result is that of `float(znorm_threshold)`, which
  under NumPy 2.x changes the result for a NumPy threshold narrower than `float64` (see Results
  change).
- **`sax_via_window` no longer slices every window when it converts all windows together.**
  Only the window-by-window code reads the slice. On a series of 100,000 points (window 100,
  PAA 4, alphabet 4) `sax_via_window` takes 124 ms, down from 135 ms (-7.8%), and
  `classification_accuracy` on the CBF test set (900 series; window 60, PAA 8, alphabet 6) takes
  158 ms, down from 166 ms (-4.7%).
- **`str_to_repair_grammar` keeps each digram's occurrences in a linked list over token
  positions,** so removing an occurrence takes constant time; it took time in proportion to the
  number of occurrences, which made long runs quadratic. On the 536,577-token SAX string of
  issue #62 (UCR anomaly archive series 300, window 400, PAA 6, alphabet 4, `"none"`) it takes
  3.1 s where it took 38.7 s, on one core of an AMD Ryzen 9 5950X; on 20,000 copies of one
  token, 0.046 s where it took 1.23 s. Per token it is still slower on long strings than on
  runs of one token (5.8 µs a token against 2.1 to 2.3 µs). The grammars are those of 2.5.0:
  the same rules, rule numbers, occurrences and intervals on 113,860 strings compared (#62).

### Other
- **Code:** dead code removed from `saxpy/repair.py` and `saxpy/rra.py`: the return value of
  `_PriorityQueue.update_digram_frequency`, which no caller read; two branches that only a token
  such as `R1` could reach, now rejected; RRA's check for a series with no window, which the
  `win_size` check excludes; the occurrences of RRA's rule for uncovered stretches, which the
  search does not read; and the unread `cover` of each RRA interval. Results do not change (#64).
- **Repository:** CI jobs get a read-only `GITHUB_TOKEN` (`permissions: contents: read`), and
  each action is pinned to the commit of a release, which Dependabot's weekly PR updates; the
  `floor` job fails if a workflow names an action by anything but a full commit SHA. Building
  saxpy requires `hatchling>=1.27,<2`; 1.27 is the first to write the license as a PEP 639
  `License-Expression`. `SECURITY.md` says how to report a vulnerability privately: through
  GitHub's private vulnerability reporting, or by email (#71).
- **Repository:** `benchmarks/rule_density.py` still gives an all-zero curve for a window longer
  than the series: it catches that error of `sax_via_window` and no other, so a run of the script
  gives the output of 2.5.0 (#67). `jupyter/vsm.ipynb` reads its data with `load_ucr_data`, and
  `SECURITY.md` lists `read_ucr_data` as deprecated.
- **Docs:** the README separates series-in functions from building blocks ("Two kinds of use")
  and adds "Your own bags and models" (#87); out-of-date statements in docstrings, comments
  and the README are corrected (#81).
- **Docs:** a new `CONTRIBUTING.md` says how to report a problem, ask a question and propose
  a change; the README links to it.
- **Benchmarks:** three files in `benchmarks/results/ucr-anomaly/` are renamed
  `results-linux.jsonl`, `results_rivals-linux.jsonl` and `env-linux.json`; the earlier names held
  a machine's name. The two keys of `env-linux.json` follow the new names. No result row changes,
  and the README block built from the files is unchanged.

## [2.5.0] — 2026-12-23

### Results change
- **RRA under numerosity reduction (`"exact"`, `"mindist"`): a rule occurrence ends where the last
  window of its last word's run ends,** as in jmotif-gi 2.2.0 (`GIUtils.toTimeSeriesInterval`).
  It ended at the first window of that run, so occurrences were short and the points after them
  had no rule coverage: the known issue of 2.3.0 and 2.4.0. Under `"exact"` and `"mindist"` a
  span changes wherever its last word stands for more than one window, and the discords can
  change with the spans. Under `"none"` a word stands for one window, and the spans are those of
  2.4.0.
- **RRA: a stretch that no rule covers and that touches the first or the last point is a
  candidate only if it is at least the window long,** under every strategy; every stretch still
  needs max(2, PAA size) points. A shorter end stretch, compared with longer spans resampled to
  its length, looked far from everything and could be reported as a discord. Results change,
  under `"none"` too, where such a stretch was a discord or the nearest neighbour of one.
  jmotif-R 1.4.0 and GrammarViz 3.1.0 keep these stretches.
- With both changes RRA can return fewer discords, or none. Most often the missing discord is a
  short end stretch, which is now neither a candidate nor a neighbour. Under numerosity reduction
  a rule interval less often has an interval of its length that starts outside its exclusion
  zone, and only such rule intervals are candidates.
- **RRA: on an exact tie in nearest-neighbour distance between a stretch that no rule covers and a
  rule interval, the stretch ranks first,** with either grammar, as in GrammarViz and jmotif-R.
  saxpy kept whichever its rarest-first order reached first, which could be
  the rule interval. Results change only on such a tie; up to the tie, the search visits the
  candidates in the same order and computes the same distances. Of 9,900 RePair configurations
  compared with jmotif-R's master (d6d02db), 75 differed and none differ now.
- **`str_to_repair_grammar`: a rule's `rule_string` is its right-hand side,** the digram the rule
  replaces (`'R3 bac'`). It was the rule's own name (`'R4'`); that is `f"R{rule.rule_id}"`. R0's
  `rule_string` and every rule's expansion, occurrences and intervals are those of 2.4.0. The
  field now means the same in RePair and Sequitur grammars, and the same as in jmotif-R 1.4.0.

### Added
- **Sequitur grammars: `str_to_sequitur_grammar`** infers from a token string the grammar that
  jmotif-gi 2.2.0 infers: the same rules, rule numbers and occurrences on each of the 24,049
  strings compared. It returns what `str_to_repair_grammar` returns. Rules are numbered in the
  order in which R0, then R1, and so on, first name them. As in jmotif-gi, a grammar can contain
  the same digram twice, or a rule named once (see the README), and a token that contains `R`, `$`
  or a backslash, or is an integer of 100000 or more, raises `ValueError`. The code is a port of
  jmotif-gi's, which is Eibe Frank's Java port of Sequitur, adapted for jMotif by Manfred Lerner
  and Pavel Senin.
- **`find_discords_rra(..., grammar="sequitur")`** takes its candidates from a Sequitur grammar,
  as GrammarViz does by default. On the 11 settings compared it returns the discords of
  GrammarViz's master after 3.1.0 (2d00ae8): the same spans, rule numbers and distances. It also
  returns GrammarViz's discords on each of 1,269 settings at 10 discords and 552 more at 2, 3
  and 10. The default, `grammar="repair"`, gives the results it gave without the argument.
- **`GrammarRule`** is the class of a rule of either grammar. `RepairRule` is kept as another
  name for it.

### Other
- **Repository:** CI also runs the tests on Python 3.14 and 3.15, which the package classifiers
  now list; macOS runs only the oldest and the newest, 3.10 and 3.15.
- **Repository:** CI type-checks `benchmarks/` with mypy as well as `saxpy/`. The mypy errors
  it reported are fixed; the scripts do the same work.
- **Repository:** `benchmarks/rule_density.py` computes the rule density curve (RePair rule
  occurrences over each point, counted as `find_discords_rra` counts its coverage) and draws it;
  `benchmarks/density_ucr.py` runs five density methods on the UCR anomaly archive.
- **Repository:** the test suite has 380 cases instead of 1,862 and runs in about a quarter of
  the time; pinned values in `tests/test_pins_*.py` replace its copies of old library code. It
  will miss some faults the full suite catches: of planted faults that either suite killed, it
  first missed 43 of 382, then 8 of 113 fresh ones. Tests for 49 of the 51 were restored or
  added; the other two change no result.
- **Docs:** the README is revised: usage sections under one heading, benchmark tables under
  Performance, release history reduced to the latest release, statements about the other
  implementations brought up to date.

## [2.4.0] — 2026-12-18

### Performance
- **SAX-VSM classification computes each class's norm once per test set,** not once per test
  series: `train_tfidf` with `classification_accuracy` on Cylinder-Bell-Funnel (30 train, 900
  test, window 60, PAA 8, alphabet 6) takes 0.18 s where it took 1.25 s on an AMD Ryzen 9
  5950X. The results are those of 2.3.0, bit for bit. Inputs that saxpy does not produce itself
  take the 2.3.0 code: a `classes` that is not a `list` or a `vectors` that is not a `dict`;
  labels other than built-in `str`, `int`, `float` and `bool`, unless all share one NumPy integer
  (not `timedelta64`), floating or string type; a label equal to an earlier one; a word that is
  not a `str`; a weight list that is not a `list` with one weight per class; a weight that is not
  a `float` or `np.float64`, or is NaN, infinite, or nonzero with magnitude outside 1e-100..1e100;
  a test bag that is not a `dict`; a count that is not an `int` or is at or beyond ±2⁶³. The type
  checks are exact: a subclass, such as a `Counter` bag or a `bool` count, also takes the 2.3.0
  code.
- **`cv_error` converts each training series to its word bag once per call** instead of once per
  fold, and computes the class norms once per fold: leave-one-out `cv_error` on CBF is 4.0×
  faster and 5-fold 3.8× (measured for this change), and `optimize_parameters` (`max_iter=10`)
  2.4× (1.27 s where it took 3.02 s on an AMD Ryzen 9 5950X, measured on the code released as
  2.4.0), with the same evaluations and the same result. A floating-point warning from
  converting a series is now issued once per series per call, not once per fold that uses it.
- **RRA computes its random-order distances in NumPy blocks** and replays the one-at-a-time
  early-abandon loop over each block, so it stops at the same distance and counts the same
  distances; it lists the random-order intervals with array operations and shuffles them with
  the draws of `random.Random.shuffle`, without its per-swap method calls. Each distance is
  summed left to right, square-rooted and divided by its length, as before: discords, distance
  counts and the state of a `random.Random` passed in are those of 2.3.0, under NumPy 2.5.5,
  1.26.4 and 1.22.4. A block that meets a floating-point condition is computed again one
  distance at a time, so an `np.seterr` setting gives the warnings and errors of 2.3.0.
  Per-discord search time at the README settings (w = 100, PAA 4, alphabet 4, two discords), best
  of 6 runs alternating with 2.3.0 on an AMD Ryzen 9 5950X: ecg0606 1.2×, stdb_308 1.5×,
  mitdbx_108 1.7× and dutch_power 1.8× faster (dutch_power 15.5 s where it took 28.5 s). An Apple
  M5 Max gives the same ratios, and 1.1×, 1.3×, 1.3× and 1.4× without the faster shuffle. On
  Python 3.15 and later the shuffle is `random.Random.shuffle` itself, until saxpy has been
  checked on that version. The faster shuffle bypasses a `shuffle` or `_randbelow` patched on the
  class `random.Random`, but honours one set on the instance passed in. Peak memory on the
  README's series rises by 2.2–7.2 MiB, for the arrays of the block being computed and the
  search's index of intervals.

### Other
- **Repository:** CI also runs the tests at the dependency floor: NumPy 1.22, scipy 1.9 and
  scikit-learn 1.4.2.
- `classify_series`, `classification_accuracy` and `cv_error` no longer call
  `saxpy.saxvsm.cosine_distance`, so replacing that function does not affect them, and
  `saxpy.saxvsm_optimize` no longer imports `cosine_distance` or `manyseries_to_wordbag`.
  `cv_error` now converts the training rows, like the held-out rows, with
  `saxpy.saxvsm_optimize.series_to_wordbag`; that is the name to replace to change either.
- **Repository:** `benchmarks/discord_bench.py` takes RRA's distance count from
  `_find_best_rra_discord`, which now returns it, since most distances no longer go through
  `_normalized_distance`.
- **Docs:** a README section reports discord discovery on the UCR Time Series Anomaly Archive
  by RRA, HOT-SAX, three one-line detectors and aeon's MERLIN and MADRID, one answer a series;
  `benchmarks/ucr_anomaly.py` runs the benchmark and generates its table.

### Known issue
- **RRA with `nr_strategy="exact"` or `"mindist"` still often misses the discord,** for the
  reason given under 2.3.0. 2.4.0 does not change it; the fix described there is planned for
  January 2027. Use `"none"` (the default) with RRA.

## [2.3.0] — 2026-12-15

### Performance
- **`sax_via_window` converts all windows together** for the `sax_type` modes `"unidim"`,
  `"independent"` and `"energy"`: z-normalization, PAA and the letter lookup run on blocks of
  windows as array operations, with the arithmetic of the per-window code and every sum still
  left to right. The words, their positions and their order are unchanged. On an AMD Ryzen 9
  5950X, on ecg0606 (n = 2,299) and a 20,000-point random walk, the `"unidim"` conversion is
  13–18× faster (13–16× on the README's four discord series); on a 1,000 × 2 series
  `"independent"` is 17–44× and `"energy"` 35× faster; on Cylinder-Bell-Funnel `cv_error` is
  7.5× and `optimize_parameters` about 9× faster, and `train_tfidf` with classification at
  (60, 8, 6) 2.3×. Peak memory rises by about 1.3 MiB. `"repeat"`, a 2-D series in `"unidim"`
  and a `znorm_threshold` that is not a `float` (`np.float32`, an int) are converted window by
  window, as before.
- **`paa` sums all segments in one array operation** in place of a Python loop over the
  points, with the same weights and the same order of additions, so its values have the same
  bits. A call is 1.15× faster for 100 points to 3 segments and 12× for 1,000 points to 100.
  RRA reduces its spans with it: on the README's four series its search is 1.07–1.29× faster
  (1.09–1.49× with its prep), and its peak memory rises by about 0.8 MiB. `paa` keeps the
  segment layout of up to 128 (length, segments) pairs for series up to 1,024 points, about
  7.4 MiB at the most.
- **`ts_to_string` looks up all letters at once** for a 1-D numeric series; the letters are
  unchanged.
- **Small inputs take up to about 40 µs longer,** a fixed cost of the array code: `paa` is
  slower up to about 50 points (3 points: about 10 µs where it took 4), `ts_to_string` up to
  4 values, `sax_by_chunking` at 8 and 30 points (6 to 12 µs), and `sax_via_window` on a
  series that holds a single window, at every window size tried (8 points: about 62 µs where
  it took 20; 128 points: 54 µs where it took 38).

### Fixes
- **A PAA size of a NumPy integer type no longer fails by accident:** `np.uint64` under
  NumPy 1.x (`TypeError`) and a narrow type at its maximum, such as `np.int8(127)`, under
  NumPy 2 (`IndexError`) now give the PAA of that size.

### Other
- **Docs:** a README section compares saxpy's SAX conversion with sktime, tslearn, pyts and
  aeon: breakpoints, PAA, a value on a breakpoint, flat series, how many words agree, features.
  `benchmarks/compare_sax_libs.py` generates its table; the libraries are not dependencies of
  saxpy.
- **Repository:** the environment line of `benchmarks/discord_bench.py` says when a run had
  uncommitted changes.
- **Correction to the 2.2.0 notes,** which say `scipy.stats.norm.ppf` "was off by up to 7 ulp
  in 116 of the 190 cuts". 116 is the count on x86-64 Linux; on arm64 macOS it is 108, with
  scipy 1.15.3 and 1.17.1 alike. Most of that difference is not scipy's: for 101 of the 190,
  on any platform, `k / a` rounded to a double has another correctly rounded quantile than
  `k / a` itself. `norm.ppf` differs from the correctly rounded quantile of the double it is
  given in 79 cuts on x86-64 Linux and 66 on arm64 macOS, by at most 3 ulp on both, with the
  same two scipy versions. The comment in `saxpy/alphabet.py` says so now.

### Known issue
- **RRA with `nr_strategy="exact"` or `"mindist"` often misses the discord.** Under numerosity
  reduction a SAX word stands for a run of windows, but a rule occurrence ends at the first
  window of its last word, and a word that RePair leaves outside every rule covers nothing.
  Short stretches at the series ends then get no rule coverage, and the search can report them
  as discords. On ecg0606 and 18 UCR anomaly archive series, chosen before any run, RRA's top
  discord with `"exact"` overlapped the exact discord in 4 of the 19 and with `"none"` in 15.
  Use `"none"` (the default) with RRA. jmotif-gi 2.2.0 already ends an occurrence where the run
  ends; saxpy and jmotif-R are to do the same in their next releases, and all three to drop
  uncovered end stretches shorter than the window.

## [2.2.0] — 2026-12-06

### Results change
- **NaN values are filled in by linear interpolation,** by the rule of jmotif-sax 2.1.0 and
  jmotif-R 1.4.0 (to be released), in every function that takes a raw series (not `znorm`, `paa`
  or `ts_to_string`). Results change on series with NaN; series without NaN give the same
  results (#39).
- **`None` in a series is NaN** and is filled in: `sax_by_chunking([None, 1, 2, 3], 2)` gives
  the words of `[1, 1, 2, 3]`, where 2.1.0 gave `cc` (#42).
- **A window whose standard deviation is below `znorm_threshold`, or NaN, becomes zeros,** as in
  jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be released), in `znorm`, the SAX conversions and the
  three searches; it was the window minus its mean, unscaled. It gets the middle letter (above 0
  for an even alphabet), and discords change on series with flat stretches (#29).
- **z-normalization uses the arithmetic of jmotif-sax 2.1.0** (sequential sums, `var =
  (sum(d**2) - sum(d)**2 / n) / n` clamped at 0): a constant window at a large offset such as
  8.3e13 gets the middle letter, and elsewhere distances can move in the last bit (#29).
- **A one-point window gets the middle letter** in `sax_via_window`'s `"unidim"` and
  `"independent"` modes, as in jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be released);
  `"repeat"` keeps its raw values (#29).
- **The alphabet cuts are the correctly rounded normal quantiles,** hard-coded;
  `scipy.stats.norm.ppf` was off by up to 7 ulp in 116 of the 190 cuts. No word changed in our
  runs (13.5 million PAA values). jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be released)
  hard-code the same 190 doubles (#43).
- **No discord is reported below `DISCORD_TOLERANCE` (1e-9),** the rule and constant of
  jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be released): the searches return the discords found
  before it, so brute force no longer reports exact repeats at 0.0. Results change only where a
  search reported a discord below 1e-9 (#31, #39).
- **RePair substitutes left to right,** as Java GI 2.1.1's `NewRepair` does, **and breaks
  frequency ties on the first occurrence,** as Java GI 2.2.0 (GI#35) and jmotif-R 1.4.0
  (jmotif-R#54), both to be released, do; GI 2.1.1 and jmotif-R 1.3.3 break ties in hash-table
  order. Grammars change on most real SAX strings, and RRA results with them (#30).
- **RRA compares a candidate with every interval outside its exclusion zone;** it skipped
  intervals that start where an occurrence of its own rule starts, and could report the wrong
  discord. On ecg0606 (w = 100, PAA 4, alphabet 4, two discords) it computes 3.4% more
  distances, and the README call takes 5–6% longer. jmotif-R 1.4.0 (to be released) makes the
  same change; GrammarViz plans it for a later release (#41).
- **RRA reports a grammar-rule interval only if an interval of its own length starts outside
  its exclusion zone;** zero-coverage runs stay candidates. On 60 random walks the top discord
  changed in 1 with `"exact"`, 3 with `"mindist"` and none with `"none"` (#42).
- **Discord distances are summed left to right,** so brute-force and HOT-SAX distances have the
  bits of jmotif-sax 2.1.0. Distances change in the last bit or two, positions only at
  near-ties. At the README settings, HOT-SAX takes up to 1.36× and RRA up to 1.21× as long;
  brute force is faster on long series and 1.34× as long at n = 2,299 (#34).
- **SAX-VSM cosine sums run in sorted word order,** so distances, classifications and CV errors
  have the same bits in every Python process; two tied classes could come out in either order
  (#41).
- **`cv_error` and `optimize_parameters` default to `random_state=0`:** k-fold CV uses the same
  folds on every call; `None` still draws new folds, and leave-one-out CV, the default, does
  not change (#42).
- **`load_ucr_data` keeps labels as written:** a whole number in decimal notation is normalized
  to its digits, now exactly, and other labels are kept (`1.5` and `1.50` are two classes);
  every numeric label was rounded. jmotif-sax 2.1.0 truncates numeric labels, so its classes
  can differ (#42).

### Now an error
- **`inf` or `-inf` in a series, or a NaN fill that overflows:** `ValueError: series must be
  finite, got Inf at index N` in every function that imputes NaN and in `interpolate_nan`. 2.1.0
  accepted it: for a 200-point random walk with `inf` at index 120, `sax_by_chunking(x, 8, 4)`
  gave `aaaadaaa`, brute force returned `[]` with a `RuntimeWarning`, and HOT-SAX reported two
  discords. jmotif-sax 2.1.0 and jmotif-R 1.4.0 (to be released) use the same message and
  compute and check the fill the same way (#41, #43).
- **A series with no valid value;** 2.1.0 returned words, empty discord lists or (RRA) a
  discord at `inf` (#39).
- **A string in a series** (`series must be numeric, got 'nan' at index 0`); 2.1.0 parsed it
  (#42).
- **A z-normalization threshold that is not finite and > 0** (0, negative, NaN or `inf`),
  before any work, in every function that takes `znorm_threshold`; 2.1.0 checked none (#33,
  #39).
- **An unknown `nr_strategy` or `sax_type`,** in `sax_via_window` and every function that calls
  it, and in `paa` (`sax_type`). Since the first release any other `nr_strategy`, `"EXACT"`
  included, meant no reduction; `"none"` means `None` (#42, #44).
- **An alphabet above 20 or a fractional alphabet size,** up front in `cuts_for_asize` and
  every SAX and discord function (#41).
- **A `win_size`** longer than the series, below 1, not an integer, `True` or `False`, in all
  three searches (#41).
- **A bad `random_state`,** in all three searches before the series is imputed: `ValueError` for
  a negative int, `TypeError` for `True`, `False` and types other than those below (#42, #44).
- **A `num_discords` below 1 or not an int raises,** in all three searches before the series is
  imputed: `ValueError` for 0 or a negative int, naming the value
  (`num_discords must be an int >= 1, got -1`), `TypeError` for `True`, `False` and a float.
  2.1.0 returned `[]` below 1 and took `True` as 1 and `2.0` as 2 (#46).
- **In `load_ucr_data`,** an infinite or NaN label in any spelling, and a series value that is
  not a number, naming the file and line (#42).
- **Wrong-shape input,** with a message: `znorm` on a 3-D array, and `paa(..., "repeat")` or
  `sax_via_window`'s `"independent"` and `"repeat"` modes on a 1-D series (#42).

### Interface changes
- **Seeds:** every discord search takes `None`, an int >= 0 or a `numpy.random.Generator`,
  NumPy integers included, on every Python; brute force and RRA also take a `random.Random`.
  Every seed still accepted gives the discords it gave (#42, #44).
- **`saxpy.znorm` and `saxpy.paa` are always the functions:** call `znorm(x)`, not
  `znorm.znorm(x)`; import a module with `importlib.import_module("saxpy.znorm")` (#42).
- **New:** `saxpy.interpolate_nan`, `saxpy.DISCORD_TOLERANCE`, and `squared_distances` and
  `squared_distances_t` in `saxpy.distance` (#34, #39).
- **`find_best_discord_hotsax`** returns `(position, 0.0)` when every NN distance is 0 and
  `(-1, -1.0)` when no window has a neighbour; it returned `(-1, 0.0)` for both (#41).
- **Log lines:** the searches log one INFO line on the `saxpy.discord` logger when they stop at
  the tolerance or because no candidate has a neighbour (#39, #41, #42).
- **Dependency lower bounds:** `numpy>=1.22`, `scipy>=1.9` (with 1.8, importing `cv_error`
  failed) and `scikit-learn>=1.4.2`; `KMeans` gets `n_init=1` explicitly, and words do not
  change (#41).

### Fixes
- **RRA** compares zero-coverage runs at their own spans (with `"exact"` or `"mindist"` it
  could raise `IndexError`), keeps a run that reaches the end of the series, and skips a
  candidate with no neighbour instead of reporting it at `inf`. Results change on series with
  two or more uncovered runs, and RRA can return fewer discords, or none (#28).
- **Multi-dimensional input:** HOT-SAX (since 2.1.0) and brute force (since 2.0.0) kept the
  smallest per-dimension distance; both now use the whole window. 2-D discords change; 1-D
  results do not (#28).
  On a 150 × 2 random walk (`np.cumsum(default_rng(4242).standard_normal((150, 2)), axis=0)`,
  w = 20, PAA 4, alphabet 4, `sax_type="independent"`) 2.0.1 gives (106, 7.535), (8, 6.827),
  2.1.0 gave (106, 4.117), (25, 3.624), and 2.2.0 gives 2.0.1's discords again.
- **`train_tfidf`** takes series of different lengths in one class; it raised `ValueError`
  (#42).
- **`cuts_for_asize`** returns a new array, so a caller's change no longer reaches later
  conversions (#41).

### Other
- **Docs:** README corrections (which functions impute, RRA's exact `nn_distance`, RePair tie
  order, 2.1.0's 2-D HOT-SAX results, performance tables), standalone snippets, absolute links
  for PyPI, and a `span_cache_mb` table from `benchmarks/span_budget.py` (#27, #37, #41, #44).
- **Repository:** `benchmarks/discord_bench.py` and `span_budget.py` are published (not in the
  sdist); the sdist `.gitignore` comment is corrected; a comment says why `"repeat"` keeps
  one-point windows raw; notebook checkpoints are untracked (#27, #31, #36, #41, #44).
- **Tests:** new tests kill an audit's 9 surviving mutants, check every z-normalization path
  against jmotif-sax 2.1.0's arithmetic, and pin two tier-B RRA distances exactly (#31, #41, #44).

Audit evidence, with numbers and reproductions: <https://github.com/seninp/saxpy/blob/master/notes/audit-2026-12.md>

## [2.1.0] — 2026-12-03

### Performance
- **HOT-SAX** — the random-phase nearest-neighbour scan computes distances in growing blocks, one
  NumPy call each, and stops exactly where the one-call-per-neighbour loop stopped. Discords,
  NN distances and distance-call counts are unchanged for every `random_state`; the search is
  1.4--3.8× faster on the README datasets (5.2× on the search phase at n = 35,040).
  Correction (2.2.0): this holds for 1-D input. On multi-dimensional input the blocked scan
  kept the smallest per-dimension distance, so 2.1.0's discords differ from 2.0.1's; see the
  2.2.0 fixes.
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
