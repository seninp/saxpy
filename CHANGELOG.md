# Changelog

All notable changes to saxpy are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- **RePair substitutes left to right and breaks frequency ties on the first occurrence** —
  saxpy took a digram's occurrences from the right, so an odd run kept the last pair
  (`a a a` gave `a R1`, R1 at token 1), where Java GI keeps the first (`R1 a`, R1 at 0). This
  has been so since the first RePair port (2.0.0). When digrams tied for the highest
  frequency, saxpy took the one queued most recently. It now substitutes left to right, as
  Java GI `NewRepair` does, and among tied digrams takes the one that occurs first in the
  current string. This tie rule is the one chosen for all three ports; Java GI and jmotif-R
  still use hash-table order. The priority queue is now a heap ordered by (frequency, first
  occurrence) instead of frequency buckets.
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
    Java's and the grammars first differ at a frequency tie, which Java breaks in hash order.
    The README RRA example (paa 3, a 3) now gives [430, 531)
    first and [311, 418) second, where it gave [1722, 1870) and [430, 531). jmotif-conformance
    `rra_rw300_seed152_exact_tail` moves from [262, 300) to [268, 300), jmotif-R's span:
    `abcd accd` (first at token 38) and `aacd abcd` (first at 42) tie at frequency 4, and the
    first now wins. On 60 seeded random walks (n = 300, seeds 5000–5059; (w, paa, a) =
    (30, 4, 4), (10, 5, 6), (20, 6, 8); two discords), the discord spans change in 113 of 180
    runs with `"none"`, 67 with `"exact"` and 20 with `"mindist"`, and only the NN distances in
    another 14, 15 and 1. Left-to-right substitution alone accounts for 101, 17 and 5 of the
    span changes. Every Python result in jmotif-conformance keeps its pass or expected-failure
    status. RePair build time is unchanged (0.18 s for the 35,040-point dutch_power string).

### Fixed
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
- **`span_cache_mb` table (README §6.0)** — re-measured in one run by the new
  `benchmarks/span_budget.py`, which also checks that every budget finds the same discords and
  can rewrite the table (`--update-readme`). The old "0 (off)" row came from an earlier
  measurement (220 s on dutch_power; 176.7 s in the same run as the other rows).
- **Benchmark scripts published** — `benchmarks/discord_bench.py` and `benchmarks/span_budget.py`
  are now in the repository, so the README's performance tables can be regenerated. The PyPI
  sdist still leaves `benchmarks/` out.
- **README snippets run on their own** — four snippets needed names from earlier blocks; each
  now has its own imports and data loading.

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
