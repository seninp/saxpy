"""RRA (Rare Rule Anomaly) discord discovery.

A pure-Python port of the RRA algorithm from the sibling jMotif C++/R project
(Senin et al., *Time series anomaly discovery with grammar-based compression*,
EDBT 2015). RRA is HOT-SAX refined with grammatical compression: instead of
fixed-length sliding-window subsequences, it searches over the variable-length
subsequences that correspond to the rules of a RePair grammar
(:func:`saxpy.repair.str_to_repair_grammar`) built from the SAX representation.

The intuition: a grammar compresses recurring structure into rules, so the
*rule coverage* of each point reflects how compressible (i.e. how typical) it is.
Rare, low-coverage subsequences are the anomaly candidates, and RRA orders the
nearest-neighbour search by coverage (rare first) -- the grammar analogue of
HOT-SAX's word-rarity ordering, over far fewer candidates.

The entry point is :func:`find_discords_rra`. It is the variable-length
counterpart to :func:`saxpy.hotsax.find_discords_hotsax`.
"""

from dataclasses import dataclass

import numpy as np

from saxpy.discord import (
    _below_tolerance,
    _check_num_discords,
    _check_seed,
    _check_win_size,
    _no_candidate,
    _python_rng,
)
from saxpy.distance import euclidean
from saxpy.impute import _impute
from saxpy.paa import paa as _paa
from saxpy.repair import str_to_repair_grammar
from saxpy.sax import sax_via_window
from saxpy.znorm import _check_znorm_threshold, _znorm_univariate


@dataclass
class RRADiscord:
    """A discovered RRA discord: a rule, its time-series span, and NN distance."""

    rule_id: int
    start: int
    end: int
    length: int
    nn_distance: float


def _paa2(ts, paa_num):
    """Fractional-boundary PAA used by RRA's length-normalizing distance.

    This is exactly :func:`saxpy.paa.paa` (overlap-weighted / fractional-boundary
    PAA): boundaries may fall between samples, and straddling samples are
    weighted by their fractional overlap. RRA uses it only to rescale the longer
    of two unequal-length subsequences down to the shorter length, so ``paa_num``
    is always ``<= len(ts)`` here.

    It delegates to ``saxpy.paa.paa`` -- the standalone loop this used to carry
    was a port of the C++ ``_paa2`` that (a) spent ~95% of ``find_discords_rra``'s
    runtime in tiny per-segment NumPy calls and (b) dropped the final sample when
    ``len/paa_num`` rounded just past an integer (the float-boundary bug the C++
    later fixed by snapping the last break to ``len``). ``saxpy.paa`` is the
    vectorized, correct fractional PAA and matches the C++ reference, so RRA now
    reuses it rather than maintaining a second copy.
    """
    ts = np.asarray(ts, dtype=float)
    if len(ts) < paa_num:
        raise ValueError("'paa_num' size is invalid")
    return _paa(ts, paa_num)


def _fast_znorm(x, znorm_threshold):
    """z-normalize a 1-D span with :func:`saxpy.znorm.znorm`'s arithmetic.

    The span cache (:class:`_SpanCache`) computes each span once per search, so the
    sequential loops cost little, and RRA distances use the same z-normalization,
    threshold test and zeros rule as the rest of saxpy and jmotif-sax. It does not
    check ``znorm_threshold``: :func:`find_discords_rra`, its only entry point, has.
    """
    return _znorm_univariate(x, znorm_threshold)


DEFAULT_SPAN_CACHE_MB = 256
"""Default memory budget, in MiB, for the RRA span cache (see :func:`find_discords_rra`)."""


class _SpanCache:
    """z-normalized spans of one RRA search, keyed by ``(start, end, target_len)``.

    Bounded by a memory budget: once the next span would exceed it, new spans are
    computed on every call as before and only the spans already stored are reused.
    The budget counts each array's data plus a fixed per-entry estimate for the
    array header, key and dict slot, so it approximates the real footprint.
    """

    _ENTRY_OVERHEAD = 256  # bytes: ndarray header, key tuple, dict slot

    def __init__(self, budget_bytes):
        self.budget = budget_bytes
        self.used = 0
        self.spans = {}

    def get(self, key):
        return self.spans.get(key)

    def put(self, key, z):
        size = z.nbytes + self._ENTRY_OVERHEAD
        if self.used + size <= self.budget:
            self.spans[key] = z
            self.used += size


def _span_znorm(series, start, end, target_len, znorm_threshold, cache):
    """z-normalized ``series[start:end]``, PAA-reduced first when ``target_len`` is shorter.

    RRA compares the same grammar spans many times (on the test series each
    (span, target length) pair recurs 9-80 times), and the PAA reduction is a
    sequential Python loop kept for bit-parity with R/Java. ``cache`` (a
    :class:`_SpanCache`, or ``None``) stores the result so each one is computed
    once; the arithmetic is unchanged, so results are bit-identical with or
    without it.
    """
    key = (start, end, target_len)
    if cache is not None:
        z = cache.get(key)
        if z is not None:
            return z
    x = series[start:end]
    if target_len != end - start:
        x = _paa2(x, target_len)
    z = _fast_znorm(x, znorm_threshold)
    if cache is not None:
        cache.put(key, z)
    return z


def _normalized_distance(
    start1, end1, start2, end2, series, znorm_threshold=0.01, ref_znorm=None, cache=None
):
    """Per-point normalized Euclidean distance between two subsequences.

    Both subsequences are **z-normalized** before the distance is taken, so the
    comparison is of shape, not amplitude/offset -- the same convention used by
    :func:`saxpy.hotsax.find_discords_hotsax` and
    :func:`saxpy.discord.find_discords_brute_force` (and by the canonical jMotif
    GrammarViz RRA). When the two spans differ in length, the longer is first
    PAA-reduced (via :func:`_paa2`) to the shorter length. The result is
    ``euclidean(znorm(a), znorm(b)) / count`` -- divided by the number of
    compared points so spans of different lengths stay comparable.

    ``ref_znorm`` is an optional precomputed z-norm of the FIRST subsequence
    (``series[start1:end1]`` at full length). The caller may pass it to avoid
    re-z-normalizing a fixed reference across many candidate comparisons; it is
    only valid (and only used) when subsequence 1 is the shorter-or-equal of the
    pair, i.e. it is compared at its full length.

    ``cache`` is an optional :class:`_SpanCache` shared across one search; see
    :func:`_span_znorm`.
    """
    len1 = end1 - start1
    len2 = end2 - start2

    if len1 <= len2:
        # subsequence 1 is used at full length; the longer (2) is PAA-reduced.
        za = (
            ref_znorm
            if ref_znorm is not None
            else _span_znorm(series, start1, end1, len1, znorm_threshold, cache)
        )
        zb = _span_znorm(series, start2, end2, len1, znorm_threshold, cache)
        count = len1
    else:
        # subsequence 1 is the longer one, so it is PAA-reduced to len2.
        za = _span_znorm(series, start1, end1, len2, znorm_threshold, cache)
        zb = _span_znorm(series, start2, end2, len2, znorm_threshold, cache)
        count = len2

    # summed left to right, as GrammarViz RRAImplementation.euclideanDistance
    return float(euclidean(za, zb) / count)


def _find_best_rra_discord(
    series,
    win_size,
    grammar,
    indexes,
    intervals,
    global_visited,
    rng,
    znorm_threshold=0.01,
    cache=None,
):
    """Find the single farthest-nearest-neighbour rule interval (one discord)."""
    best_position = -1
    best_length = -1
    best_rule = 0
    best_distance = -1.0

    n_intervals = len(intervals)

    for c in intervals:
        if not c.candidate or c.start in global_visited:
            continue

        # Exclusion zone scales with this interval's length (variable-length): an
        # interval whose start lies in [mark_start, mark_end) is not a neighbour of c.
        # Any other interval is, whatever its rule or length; ``compared`` only saves
        # computing the same (start, end) distance twice.
        mark_start = max(0, c.start - (c.end - c.start))
        mark_end = min(len(series), c.end)
        compared = set()

        nn_distance = np.inf
        do_random_search = True

        # The reference interval c is fixed for this whole iteration and is
        # always compared at its full length, so z-normalize it ONCE and reuse
        # it across every candidate (avoids re-z-norming it thousands of times).
        c_len = c.end - c.start
        c_znorm = _span_znorm(series, c.start, c.end, c_len, znorm_threshold, cache)

        # Search same-rule occurrences first (likely close), early-abandoning.
        for occ_start, occ_end in grammar[c.rule_id].intervals:
            if c.rule_id == -1:
                # zero-coverage runs are stored as series positions, not token indexes
                start, end = occ_start, occ_end
            else:
                start = indexes[occ_start]
                end = indexes[occ_end] + win_size
            if mark_start <= start < mark_end or (start, end) in compared:
                continue
            compared.add((start, end))
            dist = _normalized_distance(
                c.start, c.end, start, end, series, znorm_threshold, ref_znorm=c_znorm, cache=cache
            )
            if dist < nn_distance:
                nn_distance = dist
            if dist < best_distance:
                do_random_search = False
                break

        if do_random_search:
            # Visit the remaining intervals in random order (a speed heuristic;
            # the farthest-NN result is order-independent except on exact ties).
            candidates = [
                j
                for j in range(n_intervals)
                if not mark_start <= intervals[j].start < mark_end
                and (intervals[j].start, intervals[j].end) not in compared
            ]
            rng.shuffle(candidates)
            for j in candidates:
                ri = intervals[j]
                dist = _normalized_distance(
                    c.start,
                    c.end,
                    ri.start,
                    ri.end,
                    series,
                    znorm_threshold,
                    ref_znorm=c_znorm,
                    cache=cache,
                )
                if dist < best_distance:
                    nn_distance = dist
                    break
                if dist < nn_distance:
                    nn_distance = dist

        # nn_distance stays inf when every other interval starts inside c's exclusion
        # zone: c has no neighbour to compare, so it cannot be a discord (GrammarViz
        # RRAImplementation accepts only nearestNeighborDist < Double.MAX_VALUE).
        if np.isfinite(nn_distance) and nn_distance > best_distance:
            best_distance = nn_distance
            best_position = c.start
            best_length = c.end - c.start
            best_rule = c.rule_id

    return RRADiscord(
        rule_id=best_rule,
        start=best_position,
        end=best_position + best_length,
        length=best_length,
        nn_distance=best_distance,
    )


@dataclass
class _Interval:
    rule_id: int
    start: int
    end: int
    cover: float = 0.0
    candidate: bool = True  # False: a neighbour of the others, never reported itself


def find_discords_rra(
    series,
    win_size,
    paa_size=3,
    alphabet_size=3,
    nr_strategy="none",
    znorm_threshold=0.01,
    num_discords=2,
    random_state=0,
    span_cache_mb=DEFAULT_SPAN_CACHE_MB,
):
    """Find discords (anomalies) with the Rare Rule Anomaly algorithm.

    Builds a RePair grammar over the SAX representation of ``series``, derives
    variable-length subsequences from the grammar rules, and searches them
    rarest-first for the subsequence whose nearest neighbour is farthest away.
    Tends to work best with larger PAA/alphabet sizes than HOT-SAX.

    Args:
        series: the 1-D input time series.
        win_size: the sliding window size for the SAX step.
        paa_size: the PAA size.
        alphabet_size: the SAX alphabet size.
        nr_strategy: numerosity-reduction strategy (``"none"``, ``"exact"``,
            ``"mindist"``); ``"none"`` (the default, matching the reference)
            keeps every window so positions stay contiguous.
        znorm_threshold: the z-normalization threshold: a window whose standard
            deviation is below it becomes zeros. Must be finite and > 0; 0, a
            negative value, NaN or ``inf`` raises ``ValueError``.
        num_discords: how many discords to report: an int >= 1 (NumPy integers
            included). 0 or a negative int raises ``ValueError``, and any other type,
            ``True`` and ``False`` included, ``TypeError``.
        random_state: seed for the phase-2 shuffle that orders the
            nearest-neighbour search. Defaults to ``0`` so RRA is deterministic
            out of the box (historical behavior). Pass an int >= 0, a
            ``numpy.random.Generator`` or a ``random.Random`` to choose a different
            trajectory, or ``None`` for an unseeded one. Only the distance-call count and
            search order depend on it; the reported discords do not. A negative int
            raises ``ValueError``, and any other type, ``True`` and ``False`` included,
            ``TypeError``, before the series is imputed.
        span_cache_mb: memory budget, in MiB, for caching z-normalized spans
            during the search (default 256). RRA compares the same grammar
            spans many times; caching them makes the search 6-9x faster on the
            README datasets at a cost of memory (about 116 MiB at n = 35,040).
            When the budget fills, stored spans are still reused and further
            spans are computed on every call. A budget well below the search's
            working set gains little, so treat it as a memory bound rather than
            a dial. ``0`` disables the cache and ``None`` removes the limit. The
            results are identical for every setting.

    Returns:
        A list of :class:`RRADiscord`, ordered by discovery (most anomalous
        first). Every ``nn_distance`` is finite and at least
        :data:`saxpy.discord.DISCORD_TOLERANCE`. A candidate whose
        exclusion zone covers the start of every other candidate has no
        neighbour and is skipped; so is a grammar-rule interval when no
        interval of its length starts outside its exclusion zone
        ``[start - length, end)`` (zero-coverage runs are kept). The search stops when the best remaining
        candidate's NN distance is below :data:`saxpy.discord.DISCORD_TOLERANCE`
        (1e-9; a repeat, exact or within rounding error), with one INFO log line. The
        list may therefore be shorter than ``num_discords``, or empty.

    The grammar's rule numbering and the random search order are not portable
    across implementations, but the reported discord regions are: see
    :func:`saxpy.repair.str_to_repair_grammar`.

    The arguments are checked in this order: ``znorm_threshold``, ``random_state``,
    ``num_discords``, then, after imputing the series, ``win_size`` and
    ``span_cache_mb``; the SAX arguments are checked when the words are built.
    """
    _check_znorm_threshold(znorm_threshold)
    _check_seed(random_state, python_rng=True)
    _check_num_discords(num_discords)
    series = np.asarray(_impute(series), dtype=float)
    _check_win_size(win_size, len(series))
    if span_cache_mb is not None and span_cache_mb < 0:
        raise ValueError("span_cache_mb must be >= 0 or None.")

    # SAX words per window. Pass nr_strategy through explicitly -- sax_via_window
    # defaults to 'exact', which would collapse equal-word runs and break the
    # position->word string composition below.
    sax_map = sax_via_window(
        series,
        win_size,
        paa_size,
        alphabet_size=alphabet_size,
        nr_strategy=nr_strategy,
        znorm_threshold=znorm_threshold,
    )

    # Invert word->[positions] to position->word, then order by position.
    position_to_word = {}
    for word, positions in sax_map.items():
        for p in positions:
            position_to_word[p] = word
    indexes = sorted(position_to_word)
    if not indexes:
        return []

    sax_str = " ".join(position_to_word[p] for p in indexes)

    grammar = str_to_repair_grammar(sax_str)

    # Map each grammar rule's token intervals to time-series intervals, and
    # accumulate a per-point coverage curve.
    intervals = []
    coverage = np.zeros(len(series), dtype=int)
    for rid, rule in grammar.items():
        if rid == 0:
            continue  # skip R0
        for t_start, t_end in rule.intervals:
            start = indexes[t_start]
            end = indexes[t_end] + win_size
            coverage[start:end] += 1
            intervals.append(_Interval(rule_id=rid, start=start, end=end))

    # Uncovered (zero-coverage) stretches become their own rule_id == -1
    # candidate intervals -- these are the most anomalous by construction.
    #
    # Skip DEGENERATE runs shorter than paa_size: a length-1 (or sub-segment)
    # uncovered stretch is not a discoverable variable-length subsequence, and it
    # is numerically pathological -- comparing any span to a length-1 interval
    # PAA-reduces both to a single point, which _fast_znorm maps to 0,
    # making the distance 0 to *everything*. Such an interval otherwise becomes a
    # spurious nn=0 "discord" and (because it poisons the best-so-far distance to
    # ~0) defeats the early-abandon, inflating the distance-call count by ~20x.
    # A common trigger: position 0 when RePair leaves the first SAX word as a
    # bare terminal in R0, leaving a single uncovered point.
    min_uncovered = max(2, paa_size)
    zero_rule = grammar.get(-1)
    if zero_rule is None:
        from saxpy.repair import RepairRule

        zero_rule = RepairRule(rule_id=-1, rule_string="xxx", expanded_rule_string="xxx")
    in_interval = False
    start = -1
    for i in range(len(coverage)):
        if coverage[i] == 0 and not in_interval:
            start = i
            in_interval = True
        elif coverage[i] > 0 and in_interval:
            if i - start >= min_uncovered:
                intervals.append(_Interval(rule_id=-1, start=start, end=i))
                zero_rule.occurrences.append(start)
                zero_rule.intervals.append((start, i))
            in_interval = False
    # a run that reaches the last point is closed here (GrammarViz getZeroIntervals); the
    # minimum length is GrammarViz filterZeroIntervalsForAnomalySearch / minUncoveredGapLength
    if in_interval and len(coverage) - start >= min_uncovered:
        intervals.append(_Interval(rule_id=-1, start=start, end=len(coverage)))
        zero_rule.occurrences.append(start)
        zero_rule.intervals.append((start, len(coverage)))
    if zero_rule.intervals:
        grammar[-1] = zero_rule

    if not intervals:
        return []

    # Order the candidate intervals "rarest first" so the early-abandoning
    # nearest-neighbour search establishes a strong best-so-far distance quickly.
    #
    # Rarity key: RULE FREQUENCY -- how many times this interval's grammar rule
    # occurs (a rule seen once is, by construction, the most anomalous pattern).
    # This matches the canonical jMotif GrammarViz (Java) RRA. ``iv.cover`` is
    # still populated (mean per-point coverage) for reference/inspection.
    #
    # NOTE -- alternative ordering: mean per-point COVERAGE (how many rules
    # overlap each point of the span). saxpy/jmotif-R historically sorted by this.
    # It is a local-density measure rather than a pattern-rarity one, and the two
    # are nearly uncorrelated (Spearman ~ -0.09 on ecg308): coverage tends to
    # surface series-edge / sparse-neighbourhood intervals, whereas rule frequency
    # surfaces genuinely once-occurring patterns. To use coverage instead, swap
    # the sort key below for ``iv.cover``:
    #     intervals.sort(key=lambda iv: iv.cover)
    # A rule interval is a candidate only if some interval of its length starts outside its
    # exclusion zone [start - length, end). Otherwise its nearest neighbour is a shorter or
    # longer interval resampled to its length, at a distance the resampling made up: on a
    # periodic series the longest rule interval was reported (sin(2 pi t / 50), w 50:
    # [203, 452) at 0.1418). Zero-coverage runs (rule -1) stay candidates. Either way every
    # interval stays a neighbour of the others. jmotif-R 1.4.0 (to be released) applies the
    # same rule; GrammarViz plans it for a later release.
    start_range = {}
    for iv in intervals:
        lo, hi = start_range.get(iv.end - iv.start, (iv.start, iv.start))
        start_range[iv.end - iv.start] = (min(lo, iv.start), max(hi, iv.start))
    for iv in intervals:
        if iv.rule_id != -1:
            length = iv.end - iv.start
            lo, hi = start_range[length]
            iv.candidate = lo < max(0, iv.start - length) or hi >= iv.end

    rule_frequency = {rid: len(rule.intervals) for rid, rule in grammar.items()}
    for iv in intervals:
        iv.cover = float(coverage[iv.start : iv.end].mean())
    intervals.sort(key=lambda iv: rule_frequency.get(iv.rule_id, 0))

    rng = _python_rng(random_state)
    global_visited = set()
    discords = []
    # z-normalized (and PAA-reduced) spans, shared by every discord of this search.
    if span_cache_mb is None:
        span_cache = _SpanCache(float("inf"))
    elif span_cache_mb > 0:
        span_cache = _SpanCache(span_cache_mb * 1024 * 1024)
    else:
        span_cache = None

    while len(discords) < num_discords:
        d = _find_best_rra_discord(
            series,
            win_size,
            grammar,
            indexes,
            intervals,
            global_visited,
            rng,
            znorm_threshold,
            cache=span_cache,
        )
        # stop when no candidate has a neighbour (-1) or the best NN distance is below
        # DISCORD_TOLERANCE: a repeat, exact or within rounding error, is not a discord
        if d.start == -1:
            _no_candidate(len(discords), num_discords, "RRA")
            break
        if _below_tolerance(d.nn_distance, len(discords), num_discords, "RRA"):
            break
        discords.append(d)
        mark_start = max(0, d.start - (d.end - d.start))
        mark_end = min(len(series), d.end)
        global_visited.update(range(mark_start, mark_end))

    return discords
