"""Argument and input checks: strategy names (ruling 41), None and strings in a series
(ruling 43), random_state types (SXP2-F14), the znorm and paa names (SXP2-F21) and
wrong-shape input (SXP2-F22)."""

import random
import re

import numpy as np
import pytest

from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax
from saxpy.impute import interpolate_nan
from saxpy.paa import paa
from saxpy.rra import find_discords_rra
from saxpy.sax import sax_by_chunking, sax_via_window
from saxpy.saxvsm import manyseries_to_wordbag, series_to_wordbag, train_tfidf
from saxpy.saxvsm_optimize import cv_error, optimize_parameters
from saxpy.znorm import znorm

WALK = np.random.default_rng(0).standard_normal(200).cumsum()
ROWS = np.array([np.random.default_rng(k).standard_normal(64).cumsum() for k in range(6)])
LABELS = np.array(["a"] * 3 + ["b"] * 3)

NR_MESSAGE = r"^nr_strategy must be one of 'exact', 'mindist', 'none' or None, got 'EXACT'$"
TYPE_MESSAGE = (
    r"^sax_type must be one of 'unidim', 'independent', 'energy' or 'repeat', got 'unidimm'$"
)


# --- ruling 41 ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda nr: sax_via_window(WALK, 20, 4, 4, nr),
        lambda nr: series_to_wordbag(WALK, 20, 4, 4, nr),
        lambda nr: manyseries_to_wordbag(ROWS, 20, 4, 4, nr),
        lambda nr: train_tfidf({"a": list(ROWS[:3]), "b": list(ROWS[3:])}, 20, 4, 4, nr),
        lambda nr: find_discords_rra(WALK, 20, 4, 4, nr),
        # paa > win: cv_error returns 1.0 without SAX work, so it checks first
        lambda nr: cv_error(ROWS, LABELS, (10, 20, 4), nr_strategy=nr),
        lambda nr: optimize_parameters(ROWS, LABELS, nr_strategy=nr, max_fun=3),
    ],
)
def test_unknown_nr_strategy_is_rejected(call):
    """Before, any string but 'exact' and 'mindist' meant no reduction: on a 200-point walk
    (w 10, PAA 3), 'EXACT', 'bogus', 'none' and None all kept 191 windows."""
    with pytest.raises(ValueError, match=NR_MESSAGE):
        call("EXACT")


@pytest.mark.parametrize(
    "call",
    [
        lambda t: sax_via_window(WALK, 20, 4, 4, None, sax_type=t),
        lambda t: find_discords_hotsax(WALK, 20, 1, 4, 4, sax_type=t),
        lambda t: paa([1.0, 2.0, 3.0, 4.0], 2, t),
    ],
)
@pytest.mark.parametrize("sax_type", ["unidimm", "bogus", "UNIDIM", "", None, 1])
def test_unknown_sax_type_is_rejected(call, sax_type):
    """Before, any other sax_type ran the 'unidim' branch: paa([1, 2, 3, 4], 2, 'bogus')
    gave [1.5, 3.5]."""
    message = (
        "^sax_type must be one of 'unidim', 'independent', 'energy' or 'repeat', "
        f"got {re.escape(repr(sax_type))}$"
    )
    with pytest.raises(ValueError, match=message):
        call(sax_type)


def test_paa_takes_every_sax_type():
    assert paa([1.0, 2.0, 3.0, 4.0], 2, "unidim").tolist() == [1.5, 3.5]
    assert paa([1.0, 2.0, 3.0, 4.0], 2, "independent").tolist() == [1.5, 3.5]
    two = [[1.0, 6.0], [2.0, 5.0], [3.0, 4.0], [4.0, 3.0]]
    assert paa(two, 2, "repeat").tolist() == [[1.5, 5.5], [3.5, 3.5]]
    assert paa(two, 2, "energy").tolist() == [[1.5, 5.5], [3.5, 3.5]]


def test_hotsax_checks_its_arguments_before_any_other_work():
    """The window is longer than the series, so a later check would raise about win_size."""
    with pytest.raises(ValueError, match=TYPE_MESSAGE):
        find_discords_hotsax(WALK[:10], 20, 1, 4, 4, sax_type="unidimm")
    with pytest.raises(TypeError, match=r"^random_state must be None, an int or a numpy"):
        find_discords_hotsax(WALK[:10], 20, 1, 4, 4, random_state="seed")
    with pytest.raises(TypeError, match=r"Generator, got Random$"):
        find_discords_hotsax(WALK, 20, 1, 4, 4, random_state=random.Random(1))


def test_none_spelled_out_keeps_every_window():
    assert sax_via_window(WALK, 20, 4, 4, "none") == sax_via_window(WALK, 20, 4, 4, None)
    assert sum(len(v) for v in sax_via_window(WALK, 20, 4, 4, "none").values()) == 181


# --- ruling 43 ------------------------------------------------------------------------


def test_none_is_imputed():
    """Before, None became NaN only after imputation, so its window became zeros: 'bb'."""
    assert sax_by_chunking([None, 1, 2, 3], 2) == sax_by_chunking([1.0, 1.0, 2.0, 3.0], 2) == "ac"
    assert interpolate_nan([1.0, None, 3.0]).tolist() == [1.0, 2.0, 3.0]
    holed = list(WALK)
    holed[50] = None
    filled = WALK.copy()
    filled[50] = WALK[49] + (WALK[51] - WALK[49]) * 1.0 / 2.0
    assert find_discords_brute_force(holed, 20, 2) == find_discords_brute_force(filled, 20, 2)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: interpolate_nan(s),
        lambda s: sax_by_chunking(s, 2),
        lambda s: sax_via_window(s, 2, 2, 3, None),
        lambda s: find_discords_hotsax(s, 2, 1, 2, 3),
        lambda s: series_to_wordbag(s, 2, 2),
    ],
)
def test_strings_are_rejected(call):
    """Before, ['nan', '1', '2', '3'] became [nan, 1, 2, 3] only after imputation ('bb')."""
    with pytest.raises(ValueError, match=r"^series must be numeric, got 'nan' at index 0$"):
        call(["nan", "1", "2", "3"])
    with pytest.raises(ValueError, match=r"^series must be numeric, got '2' at index 2$"):
        call([0.0, 1.0, "2", 3.0])


@pytest.mark.parametrize(
    "series, message",
    [
        ([0.0, b"1", 2.0, 3.0], r"^series must be numeric, got b'1' at index 1$"),
        (
            np.array(["nan", 1.0, 2.0, 3.0], dtype=object),
            r"^series must be numeric, got 'nan' at index 0$",
        ),
        (
            np.array([1.0, 2.0, "3", 4.0], dtype=object),
            r"^series must be numeric, got '3' at index 2$",
        ),
    ],
)
def test_bytes_and_object_arrays_are_scanned(series, message):
    with pytest.raises(ValueError, match=message):
        interpolate_nan(series)
    with pytest.raises(ValueError, match=message):
        sax_by_chunking(series, 2)


def test_a_string_in_two_dimensions_names_row_and_column():
    rows = np.column_stack([WALK[:30], WALK[30:60]]).astype(object)
    rows[10, 1] = "x"
    with pytest.raises(ValueError, match=r"^series must be numeric, got 'x' at index \(10, 1\)$"):
        sax_via_window(rows, 10, 3, 3, None, sax_type="independent")


def test_strings_in_sax_vsm_data_are_rejected():
    data = {"a": [list(ROWS[0][:5]) + ["x"]] + list(ROWS[1:3]), "b": list(ROWS[3:])}
    with pytest.raises(ValueError, match=r"^series must be numeric, got 'x' at index 5$"):
        train_tfidf(data, 20, 4, 4)


# --- SXP2-F14 -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "search",
    [
        lambda rs: find_discords_brute_force(WALK, 20, 2, random_state=rs),
        lambda rs: find_discords_hotsax(WALK, 20, 2, 4, 4, random_state=rs),
        lambda rs: find_discords_rra(WALK, 20, 4, 4, "none", 0.01, 2, random_state=rs),
    ],
)
def test_every_search_takes_none_an_int_or_a_generator(search):
    """Before, on Python 3.11 and later, brute force and RRA raised TypeError for a numpy
    Generator and for a NumPy integer such as np.int64(3)."""
    expected = search(0)
    for rs in (None, 7, np.int64(3), np.uint8(3), np.random.default_rng(3)):
        assert search(rs) == expected


@pytest.mark.parametrize(
    "search, accepted",
    [
        (lambda rs: find_discords_brute_force(WALK, 20, 2, random_state=rs), "random.Random"),
        (
            lambda rs: find_discords_hotsax(WALK, 20, 2, 4, 4, random_state=rs),
            "numpy.random.Generator",
        ),
        (
            lambda rs: find_discords_rra(WALK, 20, 4, 4, "none", 0.01, 2, random_state=rs),
            "random.Random",
        ),
    ],
)
@pytest.mark.parametrize(
    "seed",
    [
        "seed",
        1.5,
        b"1",
        [1, 2],
        np.random.SeedSequence(1),
        np.random.PCG64(1),
        np.random.RandomState(1),
    ],
)
def test_one_rule_for_seed_types(search, accepted, seed):
    """Before, HOT-SAX passed random_state to numpy's default_rng, which took a SeedSequence,
    a PCG64 or a RandomState and raised its own message for a str; brute force and RRA
    passed it to random.Random, which took a str, a float or bytes."""
    with pytest.raises(TypeError, match=rf"^random_state must be None, an int.* {accepted}, got "):
        search(seed)


def test_a_generator_seed_advances_the_generator():
    g = np.random.default_rng(3)
    before = g.bit_generator.state
    find_discords_brute_force(WALK, 20, 1, random_state=g)
    assert g.bit_generator.state != before


@pytest.mark.parametrize(
    "search",
    [
        lambda rs: find_discords_brute_force(WALK, 20, 2, random_state=rs),
        lambda rs: find_discords_rra(WALK, 20, 4, 4, "none", 0.01, 2, random_state=rs),
    ],
)
def test_other_random_state_types_are_rejected(search):
    assert search(random.Random(1)) == search(0)
    with pytest.raises(TypeError, match=r"^random_state must be None, an int, a numpy"):
        search("seed")


# --- ruling 58: negative and bool seeds ----------------------------------------------

SEARCHES = {
    "brute_force": lambda x, rs: find_discords_brute_force(x, 20, 2, random_state=rs),
    "hotsax": lambda x, rs: find_discords_hotsax(x, 20, 2, 4, 4, random_state=rs),
    "rra": lambda x, rs: find_discords_rra(x, 20, 4, 4, "none", 0.01, 2, random_state=rs),
}


@pytest.mark.parametrize("name", sorted(SEARCHES))
@pytest.mark.parametrize("seed", [-1, -(2**40), np.int64(-1), np.int8(-3)])
def test_a_negative_seed_is_rejected(name, seed):
    """Before, HOT-SAX raised NumPy's 'expected non-negative integer' and brute force and
    RRA ran, random.Random taking the absolute value."""
    message = rf"^random_state must be an int >= 0, got {int(seed)}$"
    with pytest.raises(ValueError, match=message):
        SEARCHES[name](WALK, seed)


@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_the_seed_is_checked_before_any_work(name):
    """A series with no valid value would raise its own error during imputation."""
    with pytest.raises(ValueError, match=r"^random_state must be an int >= 0, got -1$"):
        SEARCHES[name](np.full(200, np.nan), -1)


@pytest.mark.parametrize("name", sorted(SEARCHES))
@pytest.mark.parametrize("seed", [True, False, np.True_])
def test_a_bool_seed_is_rejected(name, seed):
    """Before, True and False were seeds 1 and 0 in all three searches."""
    with pytest.raises(TypeError, match=r"^random_state must be None, an int.*, got bool"):
        SEARCHES[name](WALK, seed)


@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_zero_and_large_seeds_still_work(name):
    expected = SEARCHES[name](WALK, 0)
    for rs in (0, np.uint64(2**63), 2**70):
        assert SEARCHES[name](WALK, rs) == expected


# --- ruling 68: the discord count ----------------------------------------------------

COUNTED = {
    "brute_force": lambda x, k, rs=None: find_discords_brute_force(x, 20, k, random_state=rs),
    "hotsax": lambda x, k, rs=None: find_discords_hotsax(x, 20, k, 4, 4, random_state=rs),
    "rra": lambda x, k, rs=0: find_discords_rra(x, 20, 4, 4, "none", 0.01, k, random_state=rs),
}


@pytest.mark.parametrize("name", sorted(COUNTED))
@pytest.mark.parametrize("count", [0, -1, np.int64(0), np.int8(-3)])
def test_a_count_below_one_is_rejected(name, count):
    """Before, all three searches returned [] for any count below 1."""
    message = rf"^num_discords must be an int >= 1, got {int(count)}$"
    with pytest.raises(ValueError, match=message):
        COUNTED[name](WALK, count)


@pytest.mark.parametrize("name", sorted(COUNTED))
@pytest.mark.parametrize(
    "count, type_name",
    [(True, "bool"), (False, "bool"), (np.True_, type(np.True_).__name__), (2.0, "float")],
)
def test_a_bool_or_float_count_is_rejected(name, count, type_name):
    """Before, True searched for one discord, False for none, and 2.0 for two."""
    with pytest.raises(TypeError, match=rf"^num_discords must be an int, got {type_name}$"):
        COUNTED[name](WALK, count)


@pytest.mark.parametrize("name", sorted(COUNTED))
def test_the_count_is_checked_after_the_seed_and_before_any_work(name):
    """A series with no valid value would raise its own error during imputation, and a
    window longer than the series its own after it."""
    with pytest.raises(ValueError, match=r"^num_discords must be an int >= 1, got 0$"):
        COUNTED[name](np.full(200, np.nan), 0)
    with pytest.raises(ValueError, match=r"^num_discords must be an int >= 1, got 0$"):
        COUNTED[name](WALK[:10], 0)
    with pytest.raises(ValueError, match=r"^random_state must be an int >= 0, got -1$"):
        COUNTED[name](WALK, 0, -1)


@pytest.mark.parametrize("name", sorted(COUNTED))
def test_counts_of_one_and_more_still_work(name):
    one = COUNTED[name](WALK, 1)
    assert len(one) == 1
    assert COUNTED[name](WALK, np.int64(1)) == one
    assert COUNTED[name](WALK, 2)[:1] == one


# --- SXP2-F21 -------------------------------------------------------------------------


def test_znorm_and_paa_are_the_functions():
    """Before, after `import saxpy.sax` (which this test module does), saxpy.znorm and
    saxpy.paa were the submodules."""
    import saxpy.sax  # noqa: F401

    assert saxpy.znorm is znorm
    assert saxpy.paa is paa


# --- SXP2-F22 -------------------------------------------------------------------------


def test_znorm_rejects_three_dimensions():
    """Before, a bare AssertionError, and no check at all under python -O."""
    with pytest.raises(ValueError, match=r"^znorm takes a 1-D series or a 2-D \(time, dims\)"):
        znorm(np.ones((3, 2, 2)))


def test_paa_repeat_rejects_one_dimension():
    """Before, IndexError: tuple index out of range."""
    with pytest.raises(ValueError, match=r"^sax_type='repeat' expects a 2-D \(time, dims\)"):
        paa([1, 2, 3], 1, "repeat")


@pytest.mark.parametrize("sax_type", ["independent", "repeat"])
def test_sax_via_window_rejects_one_dimension(sax_type):
    """Before, IndexError; 'energy' already said this."""
    message = f"^Must pass a multidimensional time-series to SAX-{sax_type.upper()}.$"
    with pytest.raises(ValueError, match=message):
        sax_via_window(WALK, 10, 3, sax_type=sax_type)
