"""Testing the visit registry implementation."""

import random

from saxpy.visit_registry import VisitRegistry


def test_clone_is_independent():
    """A clone shares no mutable state with its source."""
    reg = VisitRegistry(10)
    clone = reg.clone()
    clone.mark_visited(5)
    assert reg.get_unvisited_count() == 10
    assert clone.get_unvisited_count() == 9


def test_get_next_unvisited_only_returns_unvisited():
    """Random selection must never return an already-visited index."""
    random.seed(0)
    reg = VisitRegistry(200)
    reg.mark_visited_range(0, 150)
    remaining = set(range(150, 200))
    for _ in range(500):
        idx = reg.get_next_unvisited()
        assert int(idx) in remaining
