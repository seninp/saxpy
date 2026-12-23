"""Testing the MINDIST check of SAX words."""

from saxpy import sax


def test_mindist():
    """Test MINDIST."""
    assert sax.is_mindist_zero("ab", "ab")
    assert sax.is_mindist_zero("ab", "bc")
    assert sax.is_mindist_zero("abcd", "bccc")

    assert 0 == sax.is_mindist_zero("ab", "bd")
    assert 0 == sax.is_mindist_zero("ab", "abc")
