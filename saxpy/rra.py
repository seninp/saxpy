"""RRA (Rare Rule Anomaly) discord discovery.

A pure-Python port of the RRA algorithm from the sibling jMotif C++/R project
(Senin et al., *Time series anomaly discovery with grammar-based compression*,
EDBT 2015). RRA is HOT-SAX refined with grammatical compression: instead of
fixed-length sliding-window subsequences, it searches over the variable-length
subsequences that correspond to the rules of a RePair or Sequitur grammar
(:func:`saxpy.repair.str_to_repair_grammar`,
:func:`saxpy.sequitur.str_to_sequitur_grammar`) built from the SAX representation.

The intuition: a grammar compresses recurring structure into rules, so the
*rule coverage* of each point reflects how compressible (i.e. how typical) it is.
Rare, low-coverage subsequences are the anomaly candidates, and RRA orders the
nearest-neighbour search by coverage (rare first) -- the grammar analogue of
HOT-SAX's word-rarity ordering, over far fewer candidates.

The entry points are :func:`find_discords_rra` (the variable-length counterpart to
:func:`saxpy.hotsax.find_discords_hotsax`) and :func:`series_to_grammar` (the
underlying grammar and time-series spans without the discord search).
"""

import random
import sys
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
from saxpy.repair import GrammarRule, str_to_repair_grammar
from saxpy.sax import sax_via_window
from saxpy.sequitur import str_to_sequitur_grammar
from saxpy.znorm import _check_znorm_threshold, _znorm_univariate


@dataclass
class RRADiscord:
    """A discovered RRA discord: a rule, its time-series span, and NN distance."""

    rule_id: int
    start: int
    end: int
    length: int
    nn_distance: float


def _run_end(indexes, t, n, win_size):
    """End (exclusive) of the series span token ``t`` stands for.

    Under numerosity reduction token ``t`` stands for the run of windows
    ``indexes[t] .. indexes[t + 1] - 1`` (the last token: up to the last window), so its
    span ends with the last window of that run. Without NR the run is one window.
    """
    last_window = indexes[t + 1] - 1 if t + 1 < len(indexes) else n - win_size
    return last_window + win_size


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

    def add(self, key, z):
        """Store ``z`` as :func:`_span_znorm` does after a miss: only if ``key`` is absent."""
        if key not in self.spans:
            self.put(key, z)


def _span_znorm(series, start, end, target_len, znorm_threshold, cache):
    """z-normalized ``series[start:end]``, PAA-reduced first when ``target_len`` is shorter.

    RRA compares the same grammar spans many times (on the test series each
    (span, target length) pair recurs 9-80 times). ``cache`` (a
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


def _block_distances(series, c_start, c_end, c_znorm, spans, znorm_threshold, cache):
    """``_normalized_distance(c_start, c_end, s, e, ...)`` for every ``(s, e)`` in ``spans``.

    Returns ``(distances, lookups)``. ``distances`` are Python floats with the bits of those
    calls. ``lookups[i]`` holds the ``(key, span)`` entries that call ``i`` looks up in
    ``cache``, in its order: ``(c_start, c_end, m)`` when ``m`` is shorter than
    ``c_end - c_start``, then ``(s, e, m)``. Each pair is compared at
    ``m = min(c_end - c_start, e - s)`` points, through the same :func:`_span_znorm`
    arithmetic, and the rows of the block are padded with zeros to the longest ``m``: a padded
    column adds ``0.0`` to a sum of squares, which leaves it unchanged, so every row is still
    summed left to right (``np.add.accumulate``), then square-rooted and divided by its ``m``.

    The block only reads ``cache``: a span it lacks is computed for this block alone, and
    :func:`_distances_in_blocks` stores it when its pair's distance is read.
    """
    c_len = c_end - c_start
    get = cache.get if cache is not None else {}.get
    computed = {}  # spans this block computes; they enter the cache only when read

    def lookup(key):
        z = get(key)
        if z is None:
            z = computed.get(key)
        if z is None:
            z = computed[key] = _span_znorm(series, *key, znorm_threshold, None)
        return z

    ms = [min(c_len, e - s) for s, e in spans]
    zb, za, lookups = [], [], []
    for (s, e), m in zip(spans, ms, strict=True):
        key = (s, e, m)
        z = lookup(key)
        zb.append(z)
        if m < c_len:  # c is PAA-reduced to the shorter length
            ref = (c_start, c_end, m)
            r = lookup(ref)
            za.append(r)
            lookups.append(((ref, r), (key, z)))
        else:
            za.append(c_znorm)
            lookups.append(((key, z),))
    width = max(ms)
    d = np.zeros((len(ms), width))
    # boolean-mask assignment fills in C order, so row i gets the ms[i] values of pair i
    d[np.arange(width) < np.array(ms)[:, None]] = np.subtract(
        np.concatenate(za), np.concatenate(zb)
    )
    d *= d
    dists = (np.sqrt(np.add.accumulate(d, axis=1)[:, -1]) / np.array(ms)).tolist()
    return dists, lookups


# The random-order scan computes its distances in blocks of 16, 32, ... up to 512 pairs, and
# at most _BLOCK_VALUES compared points per block (8 MiB per array). Small first blocks compute
# few spans past the point where the scan stops; on the README's series, blocks of up to 4096
# were no faster.
_FIRST_BLOCK = 16
_MAX_BLOCK = 512
_BLOCK_VALUES = 1 << 20


def _distances_in_blocks(series, c_start, c_end, c_znorm, spans, order, znorm_threshold, cache):
    """Yield the distance from ``series[c_start:c_end]`` to ``spans[j]`` for each ``j`` in
    ``order``, in order.

    The distances are computed a block at a time by :func:`_block_distances`; a caller that
    stops early leaves the rest of the last block unread and no further block computed. A
    block's spans enter ``cache`` only as their pairs' distances are read, in the order and
    under the budget of 2.3.0's one-at-a-time calls, so the cache holds 2.3.0's spans.

    A block runs with every floating-point condition raising. If one occurs (an underflow on
    extreme values, for example), the block's distances are dropped. Its pairs are then
    computed as they are read, one at a time, by :func:`_normalized_distance` under the
    caller's ``np.seterr``, as in 2.3.0, so the warnings and errors are those of 2.3.0.
    A dropped block has stored nothing in the cache.
    """
    pos, block = 0, _FIRST_BLOCK
    max_rows = max(1, _BLOCK_VALUES // (c_end - c_start))
    while pos < len(order):
        rows = min(block, max_rows)
        pairs = [spans[j] for j in order[pos : pos + rows]]
        try:
            with np.errstate(all="raise"):
                dists, lookups = _block_distances(
                    series, c_start, c_end, c_znorm, pairs, znorm_threshold, cache
                )
        except FloatingPointError:
            for s, e in pairs:
                yield _normalized_distance(
                    c_start, c_end, s, e, series, znorm_threshold, ref_znorm=c_znorm, cache=cache
                )
        else:
            if cache is None:
                yield from dists
            else:
                for dist, entries in zip(dists, lookups, strict=True):
                    for key, z in entries:
                        cache.add(key, z)
                    yield dist
        pos += rows
        block = min(2 * block, _MAX_BLOCK)


_SHUFFLE_CHECKED = ((3, 10), (3, 11), (3, 12), (3, 13), (3, 14))


def _shuffle(x, rng):
    """``rng.shuffle(x)``, with the same result and the same draws from ``rng``.

    For a ``random.Random`` itself (not a subclass, which may draw otherwise), on a Python in
    ``_SHUFFLE_CHECKED``, this copies the loop of CPython's ``Random.shuffle`` and
    ``_randbelow_with_getrandbits`` without their per-swap method calls: for ``i`` from
    ``len(x) - 1`` down to 1, ``x[i]`` is swapped with ``x[j]``, where ``j`` is
    ``getrandbits(k)``, ``k`` the bit length of ``i + 1``, drawn again until it is at most
    ``i``. The bit length is computed once per run of ``i`` that shares it, about 20% faster
    than once per ``i`` (Apple M5 Max, Python 3.10-3.14). Any other ``rng``, an instance with
    its own ``shuffle`` or ``_randbelow``, and any Python not in ``_SHUFFLE_CHECKED`` get
    ``rng.shuffle`` itself; an instance's own ``getrandbits`` is called by both paths alike.
    A Python is added to ``_SHUFFLE_CHECKED`` only once ``test_shuffle_draws_as_random_shuffle``
    passes on it in CI.
    """
    if (
        type(rng) is not random.Random
        or vars(rng).keys() & {"shuffle", "_randbelow"}
        or sys.version_info[:2] not in _SHUFFLE_CHECKED
    ):
        rng.shuffle(x)
        return
    getrandbits = rng.getrandbits
    top = len(x) - 1
    while top >= 1:
        k = (top + 1).bit_length()
        low = (1 << (k - 1)) - 1  # i + 1 has bit length k for i from low to top
        for i in range(top, low - 1, -1):
            j = getrandbits(k)
            while j > i:
                j = getrandbits(k)
            x[i], x[j] = x[j], x[i]
        top = low - 1


def _find_best_rra_discord(
    series,
    grammar,
    intervals,
    global_visited,
    rng,
    znorm_threshold=0.01,
    cache=None,
):
    """Find the single farthest-nearest-neighbour rule interval (one discord).

    Returns the discord and the number of distances the search compared: a distance computed
    in a block past the point where the scan stops is not counted.
    """
    best_position = -1
    best_length = -1
    best_rule = 0
    best_distance = -1.0
    distance_calls = 0

    spans = [(iv.start, iv.end) for iv in intervals]
    starts = np.array([iv.start for iv in intervals], dtype=np.intp)
    by_span = {}  # (start, end) -> the indexes of the intervals with that span
    for j, span in enumerate(spans):
        by_span.setdefault(span, []).append(j)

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
        for start, end in grammar[c.rule_id].spans:
            if mark_start <= start < mark_end or (start, end) in compared:
                continue
            compared.add((start, end))
            dist = _normalized_distance(
                c.start, c.end, start, end, series, znorm_threshold, ref_znorm=c_znorm, cache=cache
            )
            distance_calls += 1
            if dist < nn_distance:
                nn_distance = dist
            if dist < best_distance:
                do_random_search = False
                break

        if do_random_search:
            # Visit the remaining intervals in random order (a speed heuristic;
            # the result does not depend on it):
            # every interval outside the zone and not compared above, ascending, then shuffled.
            outside = (starts < mark_start) | (starts >= mark_end)
            for span in compared:
                outside[by_span.get(span, [])] = False
            candidates = np.flatnonzero(outside).tolist()
            _shuffle(candidates, rng)
            # _distances_in_blocks computes the distances in blocks and yields them one at a
            # time, so the loop stops where 2.3.0's loop stopped: nn_distance and
            # distance_calls are those of 2.3.0.
            for dist in _distances_in_blocks(
                series, c.start, c.end, c_znorm, spans, candidates, znorm_threshold, cache
            ):
                distance_calls += 1
                if dist < best_distance:
                    nn_distance = dist
                    break
                if dist < nn_distance:
                    nn_distance = dist

        # nn_distance stays inf when every other interval starts inside c's exclusion
        # zone: c has no neighbour to compare, so it cannot be a discord (GrammarViz
        # RRAImplementation accepts only nearestNeighborDist < Double.MAX_VALUE).
        # On an exact tie an uncovered stretch (rule -1) replaces a rule interval, as in
        # GrammarViz and jmotif-R (ruling 2026-12-21). A candidate tied with the best is
        # never abandoned, so its nn_distance is exact.
        if np.isfinite(nn_distance) and (
            nn_distance > best_distance
            or (nn_distance == best_distance and c.rule_id == -1 and best_rule != -1)
        ):
            best_distance = nn_distance
            best_position = c.start
            best_length = c.end - c.start
            best_rule = c.rule_id

    discord = RRADiscord(
        rule_id=best_rule,
        start=best_position,
        end=best_position + best_length,
        length=best_length,
        nn_distance=best_distance,
    )
    return discord, distance_calls


def _series_to_grammar(
    series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold, grammar
):
    """Build the SAX grammar of an imputed float ``series`` with validated ``win_size``,
    populate each non-R0 rule's ``spans``, and return the grammar rules."""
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
    if not (isinstance(grammar, str) and grammar in ("repair", "sequitur")):
        raise ValueError(f"grammar must be one of 'repair', 'sequitur', got {grammar!r}")

    # Invert word->[positions] to position->word, then order by position.
    position_to_word = {}
    for word, positions in sax_map.items():
        for p in positions:
            position_to_word[p] = word
    indexes = sorted(position_to_word)

    sax_str = " ".join(position_to_word[p] for p in indexes)

    infer = str_to_sequitur_grammar if grammar == "sequitur" else str_to_repair_grammar
    grammar_rules = infer(sax_str)

    n = len(series)
    for rid, rule in grammar_rules.items():
        if rid == 0:
            continue
        rule.spans = [
            (indexes[t_start], _run_end(indexes, t_end, n, win_size))
            for t_start, t_end in rule.intervals
        ]
    return grammar_rules


def series_to_grammar(
    series,
    win_size,
    paa_size=3,
    alphabet_size=3,
    nr_strategy="none",
    znorm_threshold=0.01,
    grammar="repair",
):
    """Infer a RePair or Sequitur grammar from a 1-D time series, with series spans.

    Discretizes ``series`` with :func:`saxpy.sax.sax_via_window`, orders the resulting
    SAX words in time, infers a grammar with :func:`saxpy.repair.str_to_repair_grammar`
    or :func:`saxpy.sequitur.str_to_sequitur_grammar`, and maps each rule's token
    intervals back to time-series spans using the same rule :func:`find_discords_rra`
    uses.

    Args:
        series: the 1-D input time series.
        win_size: the sliding window size for the SAX step: an integer from 1 to
            the series length (NumPy integers and 0-d integer arrays included,
            booleans not).
        paa_size: the PAA size.
        alphabet_size: the SAX alphabet size.
        nr_strategy: numerosity-reduction strategy (``"none"``, ``"exact"``,
            ``"mindist"`` or ``None``); ``"none"`` (the default, matching
            :func:`find_discords_rra`) keeps every window.
        znorm_threshold: the z-normalization threshold: a window whose standard
            deviation is below it becomes zeros. Must be finite and > 0; 0, a
            negative value, NaN or ``inf`` raises ``ValueError``.
        grammar: the grammar to infer: ``"repair"`` (the default,
            :func:`saxpy.repair.str_to_repair_grammar`) or ``"sequitur"``
            (:func:`saxpy.sequitur.str_to_sequitur_grammar`), in lower case. Any
            other value raises ``ValueError``.

    Returns:
        The ``dict`` mapping ``rule_id -> GrammarRule`` that
        :func:`saxpy.repair.str_to_repair_grammar` or
        :func:`saxpy.sequitur.str_to_sequitur_grammar` returns for the series' SAX
        string, including rule 0 (R0). Each rule other than R0 also carries ``spans``:
        a list of ``(start, end)`` pairs of Python ``int``, one per entry of
        ``intervals`` and in the same order. ``start`` is the 0-based index of the first
        point, and ``end`` is exclusive. Under ``"exact"`` and ``"mindist"`` numerosity
        reduction, ``end`` is the end of the last window in the last token's run, as in
        :func:`find_discords_rra`. R0 has no spans (``[]``). ``intervals`` and
        ``spans`` record occurrences in the grammar's parse, not necessarily every
        literal match of ``expanded_rule_string``. Zero-coverage stretches
        (``rule_id == -1``) belong to :func:`find_discords_rra` and are not included.

    The arguments are checked in the order :func:`find_discords_rra` checks them:
    ``znorm_threshold``, then the series is imputed, ``win_size``, the SAX arguments
    when the words are built, and ``grammar``.
    """
    _check_znorm_threshold(znorm_threshold)
    series = np.asarray(_impute(series), dtype=float)
    win_size = _check_win_size(win_size, len(series))
    return _series_to_grammar(
        series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold, grammar
    )


@dataclass
class _Interval:
    rule_id: int
    start: int
    end: int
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
    grammar="repair",
):
    """Find discords (anomalies) with the Rare Rule Anomaly algorithm.

    Builds a RePair or Sequitur grammar over the SAX representation of ``series``, derives
    variable-length subsequences from the grammar rules, and searches them
    rarest-first for the subsequence whose nearest neighbour is farthest away.
    Tends to work best with larger PAA/alphabet sizes than HOT-SAX.

    Args:
        series: the 1-D input time series.
        win_size: the sliding window size for the SAX step: an integer from 1 to
            the series length (NumPy integers and 0-d integer arrays included,
            booleans not).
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
            spans many times; caching them speeds up the search at a cost of
            memory (see the README's RRA span cache section for times and sizes).
            When the budget fills, stored spans are still reused and further
            spans are computed on every call. A budget well below the search's
            working set gains little, so treat it as a memory bound rather than
            a dial. ``0`` disables the cache and ``None`` removes the limit; a
            negative value or NaN raises ``ValueError``. The results are identical
            for every setting.
        grammar: the grammar the rules come from: ``"repair"`` (the default,
            :func:`saxpy.repair.str_to_repair_grammar`) or ``"sequitur"``
            (:func:`saxpy.sequitur.str_to_sequitur_grammar`, the grammar GrammarViz
            uses by default), in lower case. Any other value raises ``ValueError``.

    Returns:
        A list of :class:`RRADiscord`, ordered by discovery (most anomalous
        first). Every ``nn_distance`` is finite and at least
        :data:`saxpy.discord.DISCORD_TOLERANCE`. A candidate whose
        exclusion zone covers the start of every other candidate has no
        neighbour and is skipped; so is a grammar-rule interval when no
        interval of its length starts outside its exclusion zone
        ``[start - length, end)`` (zero-coverage runs are kept, except one at a series
        end shorter than the window, which is no interval at all: neither a candidate nor
        a neighbour). The search stops when the best remaining
        candidate's NN distance is below :data:`saxpy.discord.DISCORD_TOLERANCE`
        (1e-9; a repeat, exact or within rounding error), with one INFO log line. The
        list may therefore be shorter than ``num_discords``, or empty.

    The grammar's rule numbering and the random search order are not portable
    across implementations, but the reported discord regions are: see
    :func:`saxpy.repair.str_to_repair_grammar`. A Sequitur grammar's rule numbers
    are jmotif-gi's.

    The arguments are checked in this order: ``znorm_threshold``, ``random_state``,
    ``num_discords``, then, after imputing the series, ``win_size`` and
    ``span_cache_mb``; the SAX arguments are checked when the words are built, and
    ``grammar`` after them.
    """
    _check_znorm_threshold(znorm_threshold)
    znorm_threshold = float(znorm_threshold)
    _check_seed(random_state, python_rng=True)
    _check_num_discords(num_discords)
    series = np.asarray(_impute(series), dtype=float)
    win_size = _check_win_size(win_size, len(series))
    if span_cache_mb is not None and not span_cache_mb >= 0:  # NaN too
        raise ValueError("span_cache_mb must be >= 0 or None.")

    grammar_rules = _series_to_grammar(
        series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold, grammar
    )

    # Accumulate a per-point coverage curve and build the search intervals from the
    # grammar's spans.
    intervals = []
    coverage = np.zeros(len(series), dtype=int)
    for rid, rule in grammar_rules.items():
        if rid == 0:
            continue  # skip R0
        for start, end in rule.spans:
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
    # The interior minimum is GrammarViz's (filterZeroIntervalsForAnomalySearch /
    # minUncoveredGapLength). A stretch at a series end also needs the window's length
    # (ruling 2026-12-15; GrammarViz after 3.1.0): a short end stretch compared
    # with longer spans resampled to its length looks far from everything and could be
    # reported as a discord.
    min_uncovered = max(2, paa_size)
    min_at_end = max(min_uncovered, win_size)
    zero_rule = grammar_rules.get(-1)
    if zero_rule is None:
        zero_rule = GrammarRule(rule_id=-1, rule_string="xxx", expanded_rule_string="xxx")
    in_interval = False
    start = -1
    for i in range(len(coverage)):
        if coverage[i] == 0 and not in_interval:
            start = i
            in_interval = True
        elif coverage[i] > 0 and in_interval:
            if i - start >= (min_uncovered if start > 0 else min_at_end):
                intervals.append(_Interval(rule_id=-1, start=start, end=i))
                zero_rule.spans.append((start, i))
            in_interval = False
    # a run that reaches the last point is closed here (GrammarViz getZeroIntervals)
    if in_interval and len(coverage) - start >= min_at_end:
        intervals.append(_Interval(rule_id=-1, start=start, end=len(coverage)))
        zero_rule.spans.append((start, len(coverage)))
    if zero_rule.spans:
        grammar_rules[-1] = zero_rule

    if not intervals:
        return []

    # Order the candidate intervals "rarest first" so the early-abandoning
    # nearest-neighbour search establishes a strong best-so-far distance quickly.
    #
    # Rarity key: RULE FREQUENCY -- how many times this interval's grammar rule
    # occurs (a rule seen once is, by construction, the most anomalous pattern).
    # This matches the canonical jMotif GrammarViz (Java) RRA. saxpy and jmotif-R once sorted
    # by mean coverage; on ecg308 the two keys are nearly uncorrelated (Spearman about -0.09).
    #
    # A rule interval is a candidate only if some interval of its length starts outside its
    # exclusion zone [start - length, end). Otherwise its nearest neighbour is a shorter or
    # longer interval resampled to its length, at a distance the resampling made up: on a
    # periodic series the longest rule interval was reported (sin(2 pi t / 50), w 50:
    # [203, 452) at 0.1418). Zero-coverage runs (rule -1) stay candidates. Either way every
    # interval stays a neighbour of the others. jmotif-R 1.4.0 and GrammarViz 3.1.0 apply
    # the same rule.
    start_range = {}
    for iv in intervals:
        lo, hi = start_range.get(iv.end - iv.start, (iv.start, iv.start))
        start_range[iv.end - iv.start] = (min(lo, iv.start), max(hi, iv.start))
    for iv in intervals:
        if iv.rule_id != -1:
            length = iv.end - iv.start
            lo, hi = start_range[length]
            iv.candidate = lo < max(0, iv.start - length) or hi >= iv.end

    rule_frequency = {rid: len(rule.spans) for rid, rule in grammar_rules.items()}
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
        d, _ = _find_best_rra_discord(
            series,
            grammar_rules,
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
