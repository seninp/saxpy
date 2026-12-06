"""Testing the alphabet cuts."""

import hashlib
import subprocess
import sys
from pathlib import Path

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


CUTS_MD5 = "19e98396bf67818b65889bb5551bddfe"  # the output of scripts/correct_cuts.py


def _table():
    return "".join(
        " ".join(f"{v:.17g}" for v in alphabet.cuts_for_asize(a)[1:]) + "\n" for a in range(2, 21)
    )


def test_cuts_are_the_correctly_rounded_quantiles():
    """Ruling 50: the cuts are hard-coded, each the double nearest to Phi^-1(k / a). Before,
    scipy's norm.ppf gave 116 of the 190 values a few ulp away, and the a = 3 pair was not
    symmetric (-0x1.b91093bfdfa2bp-2 against 0x1.b91093bfdfa29p-2)."""
    assert hashlib.md5(_table().encode()).hexdigest() == CUTS_MD5
    assert alphabet.cuts_for_asize(3)[1].hex() == "-0x1.b91093bfdfa2ap-2"
    assert alphabet.cuts_for_asize(4)[3].hex() == "0x1.5956b87528a49p-1"


@pytest.mark.parametrize("a", range(2, 21))
def test_cuts_are_symmetric_and_increasing(a):
    cuts = alphabet.cuts_for_asize(a)[1:]
    assert cuts.tolist() == (-cuts[::-1]).tolist()
    assert np.all(np.diff(cuts) > 0)


def test_generator_script_prints_the_table():
    """Runs scripts/correct_cuts.py when mpmath is installed (it is not a dependency)."""
    pytest.importorskip("mpmath")
    script = Path(__file__).resolve().parent.parent / "scripts" / "correct_cuts.py"
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert out.stdout == _table()
