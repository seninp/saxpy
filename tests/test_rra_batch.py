"""RRA's random-order scan in NumPy blocks: the shuffle and the block schedule.

``_find_best_rra_discord`` builds the list of random-order neighbours with array operations,
shuffles it with ``_shuffle`` (the draws of ``random.Random.shuffle``), computes the distances
in blocks (``_block_distances``) and replays the one-call-per-neighbour loop over each block.
The discords and distance counts of the search are pinned in ``test_pins_rra.py``.
"""

import random
import sys

import numpy as np
import pytest

import saxpy.rra as rra
from saxpy.rra import _span_znorm, find_discords_rra


def _walk(seed, n=300):
    return np.random.default_rng(seed).standard_normal(n).cumsum()


def test_a_random_subclass_draws_through_its_own_shuffle():
    seen = []

    class Logged(random.Random):
        def shuffle(self, x):
            seen.append(len(x))
            super().shuffle(x)

    x, y = list(range(50)), list(range(50))
    rra._shuffle(x, Logged(1))
    random.Random(1).shuffle(y)
    assert seen == [50] and x == y


def test_an_unchecked_python_shuffles_with_random_shuffle(monkeypatch):
    seen = []
    shuffle = random.Random.shuffle

    def spy(self, x):
        seen.append(len(x))
        shuffle(self, x)

    monkeypatch.setattr(random.Random, "shuffle", spy)
    monkeypatch.setattr(rra, "_SHUFFLE_CHECKED", ())
    x, y = list(range(30)), list(range(30))
    rra._shuffle(x, random.Random(2))
    shuffle(random.Random(2), y)
    assert seen == [30] and x == y


@pytest.mark.parametrize("seed", [0])
def test_shuffle_draws_as_random_shuffle(monkeypatch, seed):
    """The copied loop against random.Random.shuffle on the Python running the test, listed in
    _SHUFFLE_CHECKED or not: a pass is the evidence for listing a new Python, a failure means
    leave it out or change _shuffle."""
    shuffle = random.Random.shuffle

    def unexpected(self, x):
        raise AssertionError("_shuffle fell back to random.Random.shuffle")

    monkeypatch.setattr(rra, "_SHUFFLE_CHECKED", (sys.version_info[:2],))
    monkeypatch.setattr(random.Random, "shuffle", unexpected)
    for n in [*range(70), 127, 128, 129, 255, 256, 257, 1000, 4097]:
        ours, theirs = random.Random(seed), random.Random(seed)
        a, b = list(range(n)), list(range(n))
        rra._shuffle(a, ours)
        shuffle(theirs, b)
        assert a == b, n
        assert ours.getstate() == theirs.getstate(), n


def test_a_block_holds_at_most_block_values_points(monkeypatch):
    """A block of more than one pair holds at most _BLOCK_VALUES points, and the cap does
    set some block sizes."""
    monkeypatch.setattr(rra, "_BLOCK_VALUES", 300)
    block, seen = rra._block_distances, []

    def checked(series, c_start, c_end, c_znorm, spans, *args):
        seen.append((len(spans), c_end - c_start))
        assert len(spans) == 1 or len(spans) * (c_end - c_start) <= 300
        return block(series, c_start, c_end, c_znorm, spans, *args)

    monkeypatch.setattr(rra, "_block_distances", checked)
    find_discords_rra(_walk(7300), 30, 4, 4, num_discords=3)
    assert any(1 < rows == 300 // c_len for rows, c_len in seen)  # the cap set a block's size


def _sizes(monkeypatch, n_spans, values=None):
    """Block sizes _distances_in_blocks asks _block_distances for, reading every distance."""
    if values is not None:
        monkeypatch.setattr(rra, "_BLOCK_VALUES", values)
    sizes, block = [], rra._block_distances

    def spy(series, c_start, c_end, c_znorm, spans, *args):
        sizes.append(len(spans))
        return block(series, c_start, c_end, c_znorm, spans, *args)

    monkeypatch.setattr(rra, "_block_distances", spy)
    series = _walk(1, 400)
    spans = [(s % 350, s % 350 + 20) for s in range(n_spans)]
    c_znorm = _span_znorm(series, 0, 30, 30, 0.01, None)
    got = list(rra._distances_in_blocks(series, 0, 30, c_znorm, spans, range(n_spans), 0.01, None))
    assert len(got) == n_spans
    return sizes


def test_block_schedule_doubles_from_first_to_max(monkeypatch):
    assert _sizes(monkeypatch, 2100) == [16, 32, 64, 128, 256, 512, 512, 512, 68]


def test_a_reference_longer_than_block_values_gets_one_row_blocks(monkeypatch):
    assert _sizes(monkeypatch, 5, values=20) == [1, 1, 1, 1, 1]


@pytest.mark.parametrize("name", ["_randbelow", "shuffle"])
def test_an_instance_with_its_own_draws_is_shuffled_by_its_own_shuffle(name):
    rng, calls = random.Random(4), []
    if name == "_randbelow":
        rng._randbelow = lambda n: calls.append(n) or n // 2
    else:
        rng.shuffle = lambda x: calls.append(len(x)) or x.reverse()
    x = list(range(30))
    rra._shuffle(x, rng)
    assert calls
    assert name != "shuffle" or x == list(range(29, -1, -1))
