"""Brute force and HOT-SAX check win_size up front, with one pair of messages (SXP2-F07).

Before, brute force failed inside numpy (`can only specify one unknown dimension`, `cannot
reshape array of size 0`) on a series shorter than the window, HOT-SAX returned [], a window
of 0 or less gave `Cannot z-normalize an empty series.`, and 20.0 gave a TypeError. True was
a window of 1.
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


@pytest.mark.parametrize(("win", "name"), [(0, "brute_force"), (True, "hotsax")])
def test_window_not_a_positive_integer(name, win):
    with pytest.raises(ValueError, match="^win_size must be a positive integer.$"):
        SEARCHES[name](WALK, win)


@pytest.mark.parametrize("name", ["brute_force", "hotsax"])
def test_window_equal_to_series_length_has_no_neighbour(name):
    """One window and no other to compare: no discord, as before."""
    assert SEARCHES[name](WALK, 19) == []
    assert SEARCHES[name](WALK, np.int64(5)) == SEARCHES[name](WALK, 5)
