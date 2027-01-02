"""Discord discovery routines."""

import logging
import numbers
import operator
import random

import numpy as np

from saxpy.distance import squared_distances_t
from saxpy.impute import _impute
from saxpy.visit_registry import VisitRegistry
from saxpy.znorm import _check_znorm_threshold, znorm

DISCORD_TOLERANCE = 1e-9
"""Smallest nearest-neighbour distance that makes a discord.

A best remaining candidate whose NN distance is below this (strictly less) has a
repeat that only rounding error separates from it, so brute force, HOT-SAX and RRA
report no discord there. When several discords are requested, the search stops at
the first such candidate and returns the discords found so far, with one INFO log
line. The rule and the value are shared with jmotif-sax 2.1.0 (brute force and HOT-SAX)
and jmotif-R 1.4.0.
"""

_log = logging.getLogger(__name__)


def _below_tolerance(nn_distance, found, requested, search):
    """True, after one log line, when ``nn_distance`` is below :data:`DISCORD_TOLERANCE`."""
    if nn_distance < DISCORD_TOLERANCE:
        _log.info(
            "%s: stopped after %d of %d discords: the best remaining nearest-neighbour "
            "distance %r is below DISCORD_TOLERANCE (%r)",
            search,
            found,
            requested,
            nn_distance,
            DISCORD_TOLERANCE,
        )
        return True
    return False


def _no_candidate(found, requested, search):
    """Log one line when a search stops because no remaining candidate has a neighbour."""
    _log.info(
        "%s: stopped after %d of %d discords: no remaining candidate has a neighbour "
        "outside its exclusion zone",
        search,
        found,
        requested,
    )


def _check_seed(random_state, python_rng=False):
    """Raise ``TypeError`` unless ``random_state`` is ``None``, an int (NumPy integers
    included, ``True`` and ``False`` not) or a ``numpy.random.Generator``; with
    ``python_rng`` a ``random.Random`` is accepted too. Raise ``ValueError`` for a negative
    int. The one rule for every discord search's ``random_state`` (ruling 58)."""
    if random_state is None or isinstance(random_state, np.random.Generator):
        return
    if isinstance(random_state, numbers.Integral) and not isinstance(random_state, bool):
        if random_state < 0:
            raise ValueError(f"random_state must be an int >= 0, got {int(random_state)}")
        return
    if python_rng and isinstance(random_state, random.Random):
        return
    accepted = (
        "None, an int, a numpy.random.Generator or a random.Random"
        if python_rng
        else "None, an int or a numpy.random.Generator"
    )
    raise TypeError(f"random_state must be {accepted}, got {type(random_state).__name__}")


def _check_num_discords(num_discords):
    """Raise ``TypeError`` unless ``num_discords`` is an int (NumPy integers included,
    ``True`` and ``False`` not), and ``ValueError`` if it is below 1. The one rule for
    every discord search's ``num_discords`` (ruling 68), styled after :func:`_check_seed`."""
    if not isinstance(num_discords, numbers.Integral) or isinstance(num_discords, bool):
        raise TypeError(f"num_discords must be an int, got {type(num_discords).__name__}")
    if num_discords < 1:
        raise ValueError(f"num_discords must be an int >= 1, got {int(num_discords)}")


def _python_rng(random_state):
    """A ``random.Random`` for ``random_state``: ``None`` or an int seeds a new one, a
    ``random.Random`` is used as is, and a ``numpy.random.Generator`` seeds a new one from
    one draw (so the Generator advances, as any use of it does)."""
    _check_seed(random_state, python_rng=True)
    if isinstance(random_state, random.Random):
        return random_state
    if isinstance(random_state, np.random.Generator):
        return random.Random(int(random_state.integers(2**63)))
    # random.Random takes only a Python int (or None): np.int64(3) raises TypeError
    return random.Random(None if random_state is None else int(random_state))


def _check_win_size(win_size, n):
    """Check that ``win_size`` is an integer from 1 to ``n``, the series length, and return
    it as a Python ``int``. NumPy integers and 0-d integer arrays are accepted; ``True``,
    ``False``, NumPy booleans and 0-d boolean arrays are not."""
    if isinstance(win_size, bool | np.bool_):  # NumPy 1.x lets operator.index take np.bool_
        raise ValueError("win_size must be a positive integer.")
    try:
        win_size = operator.index(win_size)
    except TypeError:
        raise ValueError("win_size must be a positive integer.") from None
    if win_size < 1:
        raise ValueError("win_size must be a positive integer.")
    if win_size > n:
        raise ValueError("win_size cannot exceed the series length.")
    return win_size


def find_discords_brute_force(
    series, win_size, num_discords=2, znorm_threshold=0.01, random_state=None
):
    """Reference O(n^2) distance-based discord discovery.

    For each candidate window the nearest-neighbour (z-normalized Euclidean)
    distance is computed against every non-overlapping window; the discord is
    the candidate whose nearest neighbour is farthest. Distance-tied candidates
    are broken deterministically on the lowest index, so the result is exact and
    reproducible.

    The search stops when the best remaining nearest-neighbour distance is below
    :data:`DISCORD_TOLERANCE` (1e-9): every remaining window then has a repeat, exact or
    within rounding error (after z-normalization, flat windows are all zeros), so it
    returns fewer than ``num_discords`` discords, or none, and logs one INFO line.
    jmotif-sax 2.1.0 and jmotif-R 1.4.0 stop there too.

    ``random_state`` (``None``, an int >= 0, a ``numpy.random.Generator`` or a
    ``random.Random``) is accepted for backward compatibility but is now **inert**:
    the search computes every candidate's exact nearest-neighbour distance with a
    single vectorized pass (no random visit order, no early abandoning), so there
    is no trajectory for a seed to influence. The returned discords are identical
    regardless of its value. A negative int raises ``ValueError``, and any other type,
    ``True`` and ``False`` included, ``TypeError``, before the series is imputed.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``, and so does a ``win_size`` that is not an integer (NumPy
    integers and 0-d integer arrays included, booleans not) from 1 to the series length.

    ``num_discords`` must be an int >= 1 (NumPy integers included): 0 or a negative int
    raises ``ValueError``, and any other type, ``True`` and ``False`` included,
    ``TypeError``. The arguments are checked in this order: ``znorm_threshold``,
    ``random_state``, ``num_discords``, then, after imputing the series, ``win_size``.
    """
    _check_znorm_threshold(znorm_threshold)
    znorm_threshold = float(znorm_threshold)
    _check_seed(random_state, python_rng=True)
    _check_num_discords(num_discords)
    series = _impute(series)
    win_size = _check_win_size(win_size, len(series))
    rng = _python_rng(random_state)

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

        if -1 == bestDiscord[0]:
            _no_candidate(len(discords), num_discords, "brute force")
            break
        if _below_tolerance(bestDiscord[1], len(discords), num_discords, "brute force"):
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
