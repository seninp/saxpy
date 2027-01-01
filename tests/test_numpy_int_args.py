"""Issue #82: NumPy integer and 0-d integer-array ``win_size`` match Python ``int`` in
values, types, warnings and length errors, while other invalid windows keep their errors."""

import warnings

import numpy as np
import pytest

from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax
from saxpy.rra import RRADiscord, find_discords_rra
from saxpy.sax import sax_via_window

WALK_200 = np.cumsum(np.random.default_rng(0).normal(size=200))
WALK_260 = np.cumsum(np.random.default_rng(7).normal(size=260))

POS_MSG = r"^win_size must be a positive integer\.$"
LEN_MSG = r"^win_size cannot exceed the series length\.$"

SEARCHES = {
    "brute_force": lambda s, w: find_discords_brute_force(s, w, num_discords=2, random_state=0),
    "hotsax": lambda s, w: find_discords_hotsax(s, win_size=w, num_discords=2, random_state=0),
    "rra": lambda s, w: find_discords_rra(s, w, 4, 3, num_discords=2, random_state=0),
}

# One type per way 2.5.0 failed: narrow (int8), unsigned (uint64: a wrapped subtraction under
# NumPy 2.x, a float64 under 1.x), a 0-d array, and a NumPy scalar in RRA's result (int64).
_DISCORD_OK = [
    ("int8", np.int8(30)),
    ("uint64", np.uint64(30)),
    ("0d_uint64", np.array(30, dtype=np.uint64)),
]
_DISCORD_BAD = [
    ("bool_true", True, POS_MSG),
    ("np_true", np.True_, POS_MSG),
    ("0d_bool", np.array(True), POS_MSG),
    ("float_over_len", 201.0, POS_MSG),
    ("zero", 0, POS_MSG),
    ("neg_one", -1, POS_MSG),
    ("str_30", "30", POS_MSG),
    ("1d_array", np.array([30]), POS_MSG),
    ("0d_over_len", np.array(201, dtype=np.int16), LEN_MSG),
]

DISCORD_CASES = [
    *(
        pytest.param(name, val, None, id=f"{name}-{cid}")
        for name in SEARCHES
        for cid, val in ((*_DISCORD_OK, ("int64", np.int64(30))) if name == "rra" else _DISCORD_OK)
    ),
    *(
        pytest.param(name, val, match, id=f"{name}-{cid}")
        for name in SEARCHES
        for cid, val, match in _DISCORD_BAD
    ),
]


def _assert_discords(got, ref):
    assert got == ref
    for item in got:
        if isinstance(item, RRADiscord):
            assert all(type(v) is int for v in (item.rule_id, item.start, item.end, item.length))
            assert type(item.nn_distance) is float
        else:
            pos, dist = item
            assert type(pos) is int and type(dist) is float


@pytest.mark.parametrize(("search", "value", "match"), DISCORD_CASES)
def test_discord_win_size(search, value, match):
    fn = SEARCHES[search]
    if match is not None:
        with pytest.raises(ValueError, match=match):
            fn(WALK_200, value)
        return
    ref = fn(WALK_200, 30)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = fn(WALK_200, value)
    assert caught == []
    _assert_discords(got, ref)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.int8(30), id="int8"),
        pytest.param(np.uint8(30), id="uint8"),
        pytest.param(np.uint64(30), id="uint64"),
        pytest.param(np.array(30, dtype=np.int8), id="0d_int8"),
    ],
)
def test_sax_via_window_win_size(value):
    ref = sax_via_window(WALK_260, 30, 4, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = sax_via_window(WALK_260, value, 4, 3)
    assert caught == []
    assert got == ref
    assert all(type(p) is int for positions in got.values() for p in positions)
