"""Brute force and HOT-SAX check win_size up front, with RRA's messages (SXP2-F07).

Before, brute force failed inside numpy (`can only specify one unknown dimension`, `cannot
reshape array of size 0`) on a series shorter than the window, HOT-SAX returned [], a window
of 0 or less gave `Cannot z-normalize an empty series.`, and 20.0 gave a TypeError.
"""

import numpy as np
import pytest

from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax

SEARCHES = {
    "brute_force": lambda s, w: find_discords_brute_force(s, w, 1),
    "hotsax": lambda s, w: find_discords_hotsax(s, w, 1, 3, 3, random_state=0),
}
WALK = np.random.default_rng(0).standard_normal(19).cumsum()


@pytest.mark.parametrize("name", sorted(SEARCHES))
@pytest.mark.parametrize("series, win", [([], 20), ([1.0], 20), (WALK, 20)])
def test_window_longer_than_series(name, series, win):
    with pytest.raises(ValueError, match="^win_size cannot exceed the series length.$"):
        SEARCHES[name](series, win)


@pytest.mark.parametrize("name", sorted(SEARCHES))
@pytest.mark.parametrize("win", [0, -5, 5.0, "5"])
def test_window_not_a_positive_integer(name, win):
    with pytest.raises(ValueError, match="^win_size must be a positive integer.$"):
        SEARCHES[name](WALK, win)


@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_window_equal_to_series_length_has_no_neighbour(name):
    """One window and no other to compare: no discord, as before."""
    assert SEARCHES[name](WALK, 19) == []
    assert SEARCHES[name](WALK, np.int64(5)) == SEARCHES[name](WALK, 5)
