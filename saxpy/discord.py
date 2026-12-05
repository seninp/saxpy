"""Discord discovery routines."""

import random

import numpy as np

from saxpy.distance import squared_distances_t
from saxpy.visit_registry import VisitRegistry
from saxpy.znorm import _check_znorm_threshold, znorm


def find_discords_brute_force(
    series, win_size, num_discords=2, znorm_threshold=0.01, random_state=None
):
    """Reference O(n^2) distance-based discord discovery.

    For each candidate window the nearest-neighbour (z-normalized Euclidean)
    distance is computed against every non-overlapping window; the discord is
    the candidate whose nearest neighbour is farthest. Distance-tied candidates
    are broken deterministically on the lowest index, so the result is exact and
    reproducible.

    The search stops when the best remaining nearest-neighbour distance is 0.0: every
    remaining window then has an exact repeat (after z-normalization, flat windows are
    all zeros), so it returns fewer than ``num_discords`` discords, or none. jmotif-sax
    brute force and HOT-SAX stop there too.

    ``random_state`` is accepted for backward compatibility but is now **inert**:
    the search computes every candidate's exact nearest-neighbour distance with a
    single vectorized pass (no random visit order, no early abandoning), so there
    is no trajectory for a seed to influence. The returned discords are identical
    regardless of its value.

    ``znorm_threshold`` must be > 0; 0, a negative value or NaN raises ``ValueError``.
    """
    _check_znorm_threshold(znorm_threshold)
    rng = random_state if isinstance(random_state, random.Random) else random.Random(random_state)

    discords = list()

    globalRegistry = VisitRegistry(len(series) - win_size + 1, rng=rng)
    znorms = np.array(
        [
            znorm(series[pos : pos + win_size], znorm_threshold)
            for pos in range(len(series) - win_size + 1)
        ]
    )

    while len(discords) < num_discords:
        bestDiscord = find_best_discord_brute_force(series, win_size, globalRegistry, znorms)

        if -1 == bestDiscord[0] or bestDiscord[1] == 0.0:
            break

        discords.append(bestDiscord)

        mark_start = max(0, bestDiscord[0] - win_size + 1)
        mark_end = bestDiscord[0] + win_size

        globalRegistry.mark_visited_range(mark_start, mark_end)

    return discords


def find_best_discord_brute_force(series, win_size, global_registry, znorms):
    """Find the single best discord among the not-yet-excluded candidates.

    The inner nearest-neighbour search is vectorized: for a candidate window,
    :func:`saxpy.distance.squared_distances_t` gives the squared Euclidean
    distance to *every* window at once, each summed left to right as in
    jmotif-sax, so the distances have Java's bits. A multi-dimensional
    ``(win_size, dims)`` window is flattened row-major, so the sum spans every
    dimension. Overlapping windows (within ``win_size`` of the
    candidate) are masked out, and the minimum gives the candidate's exact NN
    distance. This replaces the former per-neighbour Python loop over
    ``early_abandoned_euclidean`` (which, per the audit, is ~47x slower per call
    in pure Python than a vectorized distance unless it abandons almost
    immediately) and matches the vectorized approach HOT-SAX already uses --
    ~90x faster on a full ECG series, with identical discords.
    """
    best_so_far_distance = -1.0
    best_so_far_index = -1

    n_windows = len(series) - win_size + 1
    index_arr = np.arange(n_windows)

    # one column per window, so each step of squared_distances_t reads a contiguous row
    znorms_t = np.ascontiguousarray(znorms.reshape(n_windows, -1).T)

    outer_registry = global_registry.clone()

    outer_idx = outer_registry.get_next_unvisited()

    while ~np.isnan(outer_idx):
        outer_registry.mark_visited(outer_idx)

        candidate_seq = znorms[outer_idx]

        # Exact NN distance to every non-overlapping window, vectorized.
        sq_dists = squared_distances_t(znorms_t, candidate_seq)
        sq_dists[np.abs(index_arr - outer_idx) < win_size] = np.inf
        nn_distance = float(np.sqrt(sq_dists.min()))

        # Tie-break deterministically on the lowest index.
        if nn_distance < np.inf and (
            nn_distance > best_so_far_distance
            or (nn_distance == best_so_far_distance and outer_idx < best_so_far_index)
        ):
            best_so_far_distance = nn_distance
            best_so_far_index = outer_idx

        outer_idx = outer_registry.get_next_unvisited()

    return best_so_far_index, best_so_far_distance
