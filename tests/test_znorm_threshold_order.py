"""Each entry point rejects a bad threshold before it touches its data: the data argument fails
the test on any use, so the check has to come first."""

import pytest

from saxpy.hotsax import find_discords_hotsax
from saxpy.sax import sax_by_chunking
from saxpy.saxvsm import (
    classification_accuracy,
    classify_manyseries,
    classify_series,
    series_to_wordbag,
)


class _Untouchable:
    """Fails the test if the entry point reads its data before checking the threshold."""

    def _touched(self, *args, **kwargs):
        raise AssertionError("data touched before the threshold check")

    __len__ = __iter__ = __getitem__ = __array__ = __contains__ = _touched
    __bool__ = __float__ = __index__ = _touched
    __array_interface__ = property(_touched)
    __array_struct__ = property(_touched)

    def __getattr__(self, name):
        self._touched()


U = _Untouchable()
CALLS = {
    "sax_by_chunking": lambda t: sax_by_chunking(U, 4, 4, t),
    "find_discords_hotsax": lambda t: find_discords_hotsax(U, 20, 1, 4, 4, t),
    "series_to_wordbag": lambda t: series_to_wordbag(U, 20, 4, 4, "exact", t),
    "classify_manyseries": lambda t: classify_manyseries(U, U, 20, 4, 4, "exact", t),
    "classify_series": lambda t: classify_series(U, U, 20, 4, 4, "exact", t),
    "classification_accuracy": lambda t: classification_accuracy(U, U, 20, 4, 4, "exact", t),
}


@pytest.mark.parametrize("bad", [0], ids=repr)
@pytest.mark.parametrize("name", sorted(CALLS))
def test_threshold_checked_before_data(name, bad):
    with pytest.raises(ValueError, match=r"^znorm_threshold must be finite and > 0, got "):
        CALLS[name](bad)
