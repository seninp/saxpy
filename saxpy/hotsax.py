"""Implements HOT-SAX."""

import numpy as np

from saxpy.discord import (
    _below_tolerance,
    _check_num_discords,
    _check_seed,
    _check_win_size,
    _no_candidate,
)
from saxpy.distance import euclidean, squared_distances
from saxpy.impute import _impute
from saxpy.sax import _check_strategy, sax_via_window
from saxpy.znorm import _check_znorm_threshold, znorm


def find_discords_hotsax(
    series,
    win_size=100,
    num_discords=2,
    paa_size=3,
    alphabet_size=3,
    znorm_threshold=0.01,
    sax_type="unidim",
    random_state=None,
):
    """HOT-SAX-driven discords discovery.

    Argument order: ``(series, win_size, num_discords, paa_size, alphabet_size,
    znorm_threshold, sax_type)`` -- ``paa_size`` precedes ``alphabet_size`` to
    match ``sax_via_window`` (changed in 2.0.0; the two were previously
    reversed, a silent footgun for positional callers).

    The random-search phase shuffles candidate visit order (an early-abandoning
    speed heuristic), but the returned discords are reproducible: a candidate's
    nearest-neighbour distance is order-independent, and exact-distance ties are
    broken deterministically on the lowest index. Results therefore do not
    depend on the RNG.

    ``random_state`` makes the search *trajectory* reproducible too: pass an int >= 0
    (NumPy integers included) or a ``numpy.random.Generator`` to seed the shuffle, so
    the distance-call count is deterministic run-to-run. The default ``None`` keeps
    the historical unseeded behavior (a fresh, independently-seeded generator each
    call; the visit order, and only the visit order, is nondeterministic). The
    returned discords are identical either way. A negative int raises ``ValueError``,
    and any other type, ``True`` and ``False`` included, ``TypeError``, before the series
    is imputed, as in brute force and RRA, which take a ``random.Random`` as well.

    The search stops when the best remaining nearest-neighbour distance is below
    :data:`saxpy.discord.DISCORD_TOLERANCE` (1e-9), as brute force does, so it can
    return fewer than ``num_discords`` discords, or none.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``, and so does a ``win_size`` that is not an integer (NumPy
    integers and 0-d integer arrays included, booleans not) from 1 to the series length.

    ``num_discords`` must be an int >= 1 (NumPy integers included): 0 or a negative int
    raises ``ValueError``, and any other type, ``True`` and ``False`` included,
    ``TypeError``. The arguments are checked in this order: ``znorm_threshold``,
    ``sax_type``, ``random_state``, ``num_discords``, then, after imputing the series,
    ``win_size``; ``paa_size`` and ``alphabet_size`` are checked when the words are built.
    """
    _check_znorm_threshold(znorm_threshold)
    znorm_threshold = float(znorm_threshold)
    _check_strategy(None, sax_type)
    _check_seed(random_state)
    _check_num_discords(num_discords)
    series = _impute(series)
    win_size = _check_win_size(win_size, len(series))
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(None if random_state is None else int(random_state))
    )
    discords = list()

    global_registry = set()

    # Z-normalized versions for every subsequence.
    znorms = np.array(
        [
            znorm(series[pos : pos + win_size], znorm_threshold)
            for pos in range(len(series) - win_size + 1)
        ]
    )

    # SAX words for every subsequence.
    sax_data = sax_via_window(
        series,
        win_size=win_size,
        paa_size=paa_size,
        alphabet_size=alphabet_size,
        nr_strategy=None,
        znorm_threshold=znorm_threshold,
        sax_type=sax_type,
    )

    """[2.0] build the 'magic' array"""
    magic_array = list()
    for k, v in sax_data.items():
        magic_array.append((k, len(v)))

    """[2.1] sort it ascending by the number of occurrences"""
    magic_array = sorted(magic_array, key=lambda tup: tup[1])

    while len(discords) < num_discords:
        best_discord = find_best_discord_hotsax(
            series, win_size, global_registry, sax_data, magic_array, znorms, rng
        )

        # -1: no candidate has a neighbour. A best candidate below DISCORD_TOLERANCE,
        # 0.0 included, is a repeat. Either way, stop with one log line.
        if -1 == best_discord[0]:
            _no_candidate(len(discords), num_discords, "HOT-SAX")
            break
        if _below_tolerance(best_discord[1], len(discords), num_discords, "HOT-SAX"):
            break

        discords.append(best_discord)

        mark_start = max(0, best_discord[0] - win_size + 1)
        mark_end = best_discord[0] + win_size

        for i in range(mark_start, mark_end):
            global_registry.add(i)

    return discords


def find_best_discord_hotsax(
    series, win_size, global_registry, sax_data, magic_array, znorms, rng=None
):
    """Find the best discord with hotsax.

    ``rng`` is an optional ``numpy.random.Generator`` for the random-search
    shuffle; ``None`` falls back to the global ``numpy.random`` (historical
    behavior).
    """
    if rng is None:
        rng = np.random

    """[3.0] define the key vars. best_so_far_distance starts below every distance, so a
    candidate at NN distance 0.0 is recorded and the caller can log it (as in brute
    force); abandoning tests dist < best_so_far_distance, which no distance meets until
    a candidate is recorded, so the search visits the same windows as from 0.0."""
    best_so_far_position = -1
    best_so_far_distance = -1.0

    distance_calls = 0

    n_windows = len(series) - win_size + 1

    """[4.0] and we are off iterating over the magic array entries"""
    for entry in magic_array:
        """[5.0] current SAX words and the number of other sequences mapping to the same SAX word."""
        curr_word = entry[0]
        occurrences = sax_data[curr_word]

        """[6.0] jumping around by the same word occurrences makes it easier to
        nail down the possibly small distance value -- so we can be efficient
        and all that..."""
        for curr_pos in occurrences:
            if curr_pos in global_registry:
                continue

            """[7.0] we don't want an overlapping subsequence"""
            mark_start = max(0, curr_pos - win_size + 1)
            mark_end = curr_pos + win_size
            visit_set = set(range(mark_start, mark_end))

            """[8.0] here is our subsequence in question"""
            cur_seq = znorms[curr_pos]

            """[9.0] let's see what is NN distance"""
            nn_dist = np.inf
            do_random_search = True

            """[10.0] ordered by occurrences search first"""
            for next_pos in occurrences:
                """[11.0] skip bad pos"""
                if next_pos in visit_set:
                    continue
                else:
                    visit_set.add(next_pos)

                """[12.0] distance we compute"""

                # NB: keep the vectorized euclidean here, NOT the element-wise
                # early_abandoned_euclidean (audit #17). Its abandoning is a
                # pure-Python per-element np.dot loop, ~47x slower per call than
                # a NumPy call on these win_size windows; unless it
                # abandons within the first ~2 elements it loses badly, and
                # swapping it in made HOT-SAX ~3x slower overall. Measured, not
                # assumed. euclidean() sums left to right, as jmotif-sax does.
                dist = euclidean(cur_seq, znorms[next_pos])
                distance_calls += 1

                """[13.0] keep the books up-to-date"""
                if dist < nn_dist:
                    nn_dist = dist
                if dist < best_so_far_distance:
                    do_random_search = False
                    break

            """[13.0] if not broken above,
            we shall proceed with random search"""
            if do_random_search:
                """[14.0] build that random visit order array: every window not
                in visit_set, ascending, then shuffled. Vectorized: the former
                per-index Python scan was O(n) interpreted work per candidate.
                The array fed to permutation() is unchanged, so the search
                trajectory is identical for a given random_state."""
                unvisited = np.ones(n_windows, dtype=bool)
                visited_idx = np.fromiter(visit_set, dtype=np.intp, count=len(visit_set))
                unvisited[visited_idx[visited_idx < n_windows]] = False
                it_order = rng.permutation(np.flatnonzero(unvisited))

                """[15.0] and go random -- in growing blocks. Each block's
                distances come from one NumPy call (the same formula as
                euclidean(), row-wise), and the scan stops at the first distance
                below best-so-far: exactly where the former one-call-per-
                neighbour loop stopped, so nn_dist, the discords and
                distance_calls are unchanged. Small first blocks keep the waste
                low when the search abandons early, which is the common case.
                Each distance is summed left to right, with euclidean()'s bits."""
                order = it_order[::-1]
                start, block = 0, 16
                while start < len(order):
                    idx = order[start : start + block]
                    # a multi-dimensional (win_size, dims) window is flattened,
                    # so the distance spans every dimension
                    dists = np.sqrt(squared_distances(znorms[idx], cur_seq))
                    below = np.flatnonzero(dists < best_so_far_distance)
                    if below.size:
                        examined = int(below[0]) + 1
                        distance_calls += examined
                        nn_dist = min(nn_dist, float(dists[:examined].min()))
                        break
                    distance_calls += len(idx)
                    nn_dist = min(nn_dist, float(dists.min()))
                    start += block
                    block = min(block * 2, 4096)

            """[17.0] and BIGGER books -- tie-break on the lowest position so
            the result matches find_discords_brute_force and never depends on
            visit order"""
            if nn_dist < np.inf and (
                nn_dist > best_so_far_distance
                or (nn_dist == best_so_far_distance and curr_pos < best_so_far_position)
            ):
                best_so_far_distance = nn_dist
                best_so_far_position = curr_pos

    # plain float either way: the occurrence loop yields np.float64, the blocked scan float
    return best_so_far_position, float(best_so_far_distance)
