"""Testing the alphabet cuts."""

import numpy as np
import pytest

from saxpy import alphabet
from saxpy.hotsax import find_discords_hotsax
from saxpy.rra import find_discords_rra
from saxpy.sax import sax_by_chunking, sax_via_window


def test_sizing():
    """Test alphabet sizes."""
    for s in range(2, 21):
        assert len(alphabet.cuts_for_asize(s)) == s


def test_returned_cuts_are_a_copy():
    """SXP2-F02: the cuts were the cached array itself, so a caller's change reached every
    later conversion (cuts_for_asize(4) then gave [-inf, 99, 0, 0.674])."""
    cuts = alphabet.cuts_for_asize(4)
    keep = cuts.copy()
    cuts[1] = 99.0
    assert alphabet.cuts_for_asize(4).tolist() == keep.tolist()
    assert sax_by_chunking(np.arange(8.0), 4, 4) == "abcd"


WALK = np.random.default_rng(0).standard_normal(100).cumsum()


@pytest.mark.parametrize(
    "call",
    [
        lambda a: alphabet.cuts_for_asize(a),
        lambda a: sax_by_chunking(WALK, 8, a),
        lambda a: sax_via_window(WALK, 20, 4, a),
        lambda a: find_discords_hotsax(WALK, 20, 1, 4, a),
        lambda a: find_discords_rra(WALK, 20, 4, a),
    ],
)
def test_alphabet_above_20_is_rejected(call):
    """SXP2-F09: a = 21 gave words until a value reached the top bins, then 'A wrong idx
    value supplied.'; HOT-SAX returned a discord."""
    with pytest.raises(ValueError, match=r"^alphabet_size must be <= 20, got 21$"):
        call(21)


def test_fractional_alphabet_is_rejected():
    """cuts_for_asize(2.5) returned 3 cuts."""
    with pytest.raises(ValueError, match=r"^alphabet_size must be a whole number, got 2.5$"):
        alphabet.cuts_for_asize(2.5)
    assert alphabet.cuts_for_asize(3.0).tolist() == alphabet.cuts_for_asize(3).tolist()
