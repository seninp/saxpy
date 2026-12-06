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
    ],
)
def test_unknown_sax_type_is_rejected(call):
    """Before, any other sax_type ran the 'unidim' branch."""
    with pytest.raises(ValueError, match=TYPE_MESSAGE):
        call("unidimm")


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
    """Before, brute force and RRA raised TypeError for a numpy Generator."""
    expected = search(0)
    for rs in (None, 7, np.random.default_rng(3)):
        assert search(rs) == expected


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
