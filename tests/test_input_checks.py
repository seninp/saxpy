"""Argument and input checks: strategy names (ruling 41), None and strings in a series
(ruling 43), random_state types (SXP2-F14), the znorm and paa names (SXP2-F21) and
wrong-shape input (SXP2-F22)."""

import random

import numpy as np
import pytest

from saxpy.discord import find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax
from saxpy.impute import interpolate_nan
from saxpy.paa import paa
from saxpy.rra import find_discords_rra
from saxpy.sax import sax_by_chunking, sax_via_window
from saxpy.saxvsm import train_tfidf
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
        lambda nr: train_tfidf({"a": list(ROWS[:3]), "b": list(ROWS[3:])}, 20, 4, 4, nr),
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
        lambda t: paa([1.0, 2.0, 3.0, 4.0], 2, t),
    ],
)
@pytest.mark.parametrize("sax_type", ["unidimm"])
def test_paa_rejects_an_unknown_sax_type(call, sax_type):
    """Before, any other sax_type ran the 'unidim' branch: paa([1, 2, 3, 4], 2, 'bogus')
    gave [1.5, 3.5]."""
    with pytest.raises(ValueError, match=TYPE_MESSAGE):
        call(sax_type)


def test_hotsax_checks_its_arguments_before_any_other_work():
    """The window is longer than the series, so a later check would raise about win_size."""
    with pytest.raises(ValueError, match=TYPE_MESSAGE):
        find_discords_hotsax(WALK[:10], 20, 1, 4, 4, sax_type="unidimm")
    with pytest.raises(TypeError, match=r"^random_state must be None, an int or a numpy"):
        find_discords_hotsax(WALK[:10], 20, 1, 4, 4, random_state="seed")
    with pytest.raises(TypeError, match=r"Generator, got Random$"):
        find_discords_hotsax(WALK, 20, 1, 4, 4, random_state=random.Random(1))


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
        lambda s: find_discords_hotsax(s, 2, 1, 2, 3),
    ],
)
def test_hotsax_rejects_strings(call):
    """Before, ['nan', '1', '2', '3'] became [nan, 1, 2, 3] only after imputation ('bb')."""
    with pytest.raises(ValueError, match=r"^series must be numeric, got 'nan' at index 0$"):
        call(["nan", "1", "2", "3"])
    with pytest.raises(ValueError, match=r"^series must be numeric, got '2' at index 2$"):
        call([0.0, 1.0, "2", 3.0])


@pytest.mark.parametrize(
    "series, message",
    [
        ([0.0, b"1", 2.0, 3.0], r"^series must be numeric, got b'1' at index 1$"),
    ],
)
def test_a_bytes_value_is_rejected(series, message):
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


def test_a_generator_seed_advances_the_generator():
    g = np.random.default_rng(3)
    before = g.bit_generator.state
    find_discords_brute_force(WALK, 20, 1, random_state=g)
    assert g.bit_generator.state != before


@pytest.mark.parametrize(
    "search",
    [
        lambda rs: find_discords_rra(WALK, 20, 4, 4, "none", 0.01, 2, random_state=rs),
    ],
)
def test_rra_takes_a_random_instance_and_rejects_a_string_seed(search):
    assert search(random.Random(1)) == search(0)
    with pytest.raises(TypeError, match=r"^random_state must be None, an int, a numpy"):
        search("seed")


# --- ruling 58: bool seeds -----------------------------------------------------------

SEARCHES = {
    "brute_force": lambda x, rs: find_discords_brute_force(x, 20, 2, random_state=rs),
}


@pytest.mark.parametrize("name", ["brute_force"])
@pytest.mark.parametrize("seed", [True])
def test_brute_force_rejects_a_bool_seed(name, seed):
    """Before, True was seed 1."""
    with pytest.raises(TypeError, match=r"^random_state must be None, an int.*, got bool"):
        SEARCHES[name](WALK, seed)


# --- ruling 68: the discord count ----------------------------------------------------

COUNTED = {
    "brute_force": lambda x, k, rs=None: find_discords_brute_force(x, 20, k, random_state=rs),
    "hotsax": lambda x, k, rs=None: find_discords_hotsax(x, 20, k, 4, 4, random_state=rs),
    "rra": lambda x, k, rs=0: find_discords_rra(x, 20, 4, 4, "none", 0.01, k, random_state=rs),
}


@pytest.mark.parametrize("name", ["hotsax"])
@pytest.mark.parametrize("count, type_name", [(True, "bool")])
def test_hotsax_rejects_a_bool_count(name, count, type_name):
    """Before, True searched for one discord."""
    with pytest.raises(TypeError, match=rf"^num_discords must be an int, got {type_name}$"):
        COUNTED[name](WALK, count)


@pytest.mark.parametrize("name", ["brute_force", "rra"])
def test_the_count_is_checked_after_the_seed_and_before_any_work(name):
    """A series with no valid value would raise its own error during imputation, and a
    window longer than the series its own after it."""
    with pytest.raises(ValueError, match=r"^num_discords must be an int >= 1, got 0$"):
        COUNTED[name](np.full(200, np.nan), 0)
    with pytest.raises(ValueError, match=r"^num_discords must be an int >= 1, got 0$"):
        COUNTED[name](WALK[:10], 0)
    with pytest.raises(ValueError, match=r"^random_state must be an int >= 0, got -1$"):
        COUNTED[name](WALK, 0, -1)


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
