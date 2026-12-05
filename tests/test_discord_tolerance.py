"""No discord is reported when its nearest-neighbour distance is below DISCORD_TOLERANCE.

A repeated sine (period 25 points, w = 50) has an exact repeat for every window, but the
sine of a shifted argument rounds differently, so the NN distances are about 1e-14 instead
of 0. Brute force and HOT-SAX stopped only at 0.0 and RRA only at <= 0, so all three
reported these round-off repeats as discords. They now stop at the first best candidate
below 1e-9 and log one INFO line.
"""

import logging

import numpy as np
import pytest

import saxpy
from saxpy.discord import DISCORD_TOLERANCE, find_discords_brute_force
from saxpy.hotsax import find_discords_hotsax
from saxpy.rra import find_discords_rra

T = np.arange(400)
REPEATED = np.sin(2 * np.pi * T / 25)
BUMP = REPEATED.copy()
BUMP[200:210] += np.hanning(10) * 1.5


def _bf(s, n):
    return find_discords_brute_force(s, 50, n)


def _hs(s, n):
    return find_discords_hotsax(s, 50, n, 4, 4, random_state=0)


def _rra(s, n):
    return [
        (d.start, d.nn_distance)
        for d in find_discords_rra(s, 50, 4, 4, nr_strategy="none", num_discords=n)
    ]


SEARCHES = {"brute_force": _bf, "hotsax": _hs}


def test_constant():
    assert DISCORD_TOLERANCE == 1e-9
    assert saxpy.DISCORD_TOLERANCE == 1e-9


@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_repeated_sine_has_no_discord(name):
    """Before: three discords at 5.7e-14, 3.5e-14 and 2.8e-14 (windows 310, 238, 164)."""
    assert SEARCHES[name](REPEATED, 3) == []


@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_bump_is_found_and_the_search_stops_below_tolerance(name):
    """The bump gives two discords; the third (6.1e-14 at window 337 before) is a repeat."""
    found = SEARCHES[name](BUMP, 3)
    assert [p for p, _ in found] == [157, 207]
    assert all(d >= DISCORD_TOLERANCE for _, d in found)


def test_rra_stops_below_tolerance():
    """RRA: the first discord is real, the next two (1.1e-15 and 6.6e-16 before) are not."""
    found = _rra(REPEATED, 3)
    assert [p for p, _ in found] == [4]
    found = _rra(BUMP, 3)
    assert [p for p, _ in found] == [205, 0]
    assert all(d >= DISCORD_TOLERANCE for _, d in found)


@pytest.mark.parametrize("name", ["brute_force", "hotsax", "rra"])
def test_one_log_line_when_stopping(name, caplog):
    search = {"brute_force": _bf, "hotsax": _hs, "rra": _rra}[name]
    with caplog.at_level(logging.INFO, logger="saxpy"):
        search(REPEATED, 3)
    records = [r for r in caplog.records if "DISCORD_TOLERANCE" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO


@pytest.mark.parametrize("name", ["brute_force", "hotsax", "rra"])
def test_no_log_line_when_all_discords_found(name, caplog):
    search = {"brute_force": _bf, "hotsax": _hs, "rra": _rra}[name]
    with caplog.at_level(logging.INFO, logger="saxpy"):
        search(BUMP, 1)
    assert not [r for r in caplog.records if "DISCORD_TOLERANCE" in r.getMessage()]


def test_distance_just_above_tolerance_is_reported():
    """The test is strict: a candidate at or above 1e-9 is still a discord. A repeat
    shifted by 2e-9 * N(0, 1) has NN distances of order 1e-8."""
    rng = np.random.default_rng(5)
    s = REPEATED + 2e-9 * rng.standard_normal(REPEATED.size)
    found = _bf(s, 1)
    assert len(found) == 1 and found[0][1] >= DISCORD_TOLERANCE
    assert _hs(s, 1) == found
