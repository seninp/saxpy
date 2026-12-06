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
    """Before: three discords at 5.7e-14, 3.5e-14 and 2.8e-14 (windows 311, 238, 164 in 2.1.0;
    310, 238, 164 on master before the tolerance)."""
    assert SEARCHES[name](REPEATED, 3) == []


@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_bump_is_found_and_the_search_stops_below_tolerance(name):
    """The bump gives two discords; the third (6.1e-14 at window 337 before) is a repeat."""
    found = SEARCHES[name](BUMP, 3)
    assert [p for p, _ in found] == [157, 207]
    assert all(d >= DISCORD_TOLERANCE for _, d in found)


def test_rra_stops_below_tolerance():
    """RRA: the first discord is real, the next two (1.1e-15 and 6.6e-16 before) are not.
    On BUMP the top discord starts at 192, as an exhaustive search over RRA's intervals
    gives; before ruling 28 RRA missed its nearest neighbour and reported 205. On REPEATED
    the discord is [0, 53): the series start, whose closest interval of its length is out
    of phase. Before ruling 36 it was [4, 253), the longest rule interval, which has no
    interval of its length outside its exclusion zone."""
    found = _rra(REPEATED, 3)
    assert [p for p, _ in found] == [0]
    found = _rra(BUMP, 3)
    assert [p for p, _ in found] == [192, 0]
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


@pytest.mark.parametrize("name", ["brute_force", "hotsax"])
def test_one_log_line_when_no_window_has_a_neighbour(name, caplog):
    """w 40 on 60 points: every window's zone covers every other start. Before, [] and no
    log line."""
    search = {
        "brute_force": lambda: find_discords_brute_force(np.arange(60.0), 40, 2),
        "hotsax": lambda: find_discords_hotsax(np.arange(60.0), 40, 2, 3, 3),
    }[name]
    with caplog.at_level(logging.INFO, logger="saxpy"):
        assert search() == []
    label = {"brute_force": "brute force", "hotsax": "HOT-SAX"}[name]
    assert [r.getMessage() for r in caplog.records] == [
        f"{label}: stopped after 0 of 2 discords: no remaining candidate has a neighbour "
        "outside its exclusion zone"
    ]


def test_rra_logs_when_no_candidate_has_a_neighbour(caplog):
    """With 'mindist' this walk keeps too few words for a repeated digram, so RePair builds
    no rule; the one interval, the zero-coverage run [0, 300), has no neighbour outside
    its zone. RRA returned [] without a word."""
    x = np.random.default_rng(0).standard_normal(300).cumsum()
    with caplog.at_level(logging.INFO, logger="saxpy"):
        assert find_discords_rra(x, 30, 4, 4, "mindist", 0.01, 3) == []
    records = [r for r in caplog.records if "no remaining candidate" in r.getMessage()]
    assert [r.getMessage() for r in records] == [
        "RRA: stopped after 0 of 3 discords: no remaining candidate has a neighbour "
        "outside its exclusion zone"
    ]
    assert records[0].levelno == logging.INFO


def test_distance_just_above_tolerance_is_reported():
    """The test is strict: a candidate at or above 1e-9 is still a discord. A repeat
    shifted by 2e-9 * N(0, 1) has NN distances of order 1e-8."""
    rng = np.random.default_rng(5)
    s = REPEATED + 2e-9 * rng.standard_normal(REPEATED.size)
    found = _bf(s, 1)
    assert len(found) == 1 and found[0][1] >= DISCORD_TOLERANCE
    assert _hs(s, 1) == found


# Every window repeats exactly, so every NN distance is 0.0 (not only below 1e-9).
EXACT_REPEATS = {"tiled": np.tile(np.arange(10.0), 40), "constant": np.zeros(200)}
ALL = {
    "brute_force": lambda s: find_discords_brute_force(s, 20, 3),
    "hotsax": lambda s: find_discords_hotsax(s, 20, 3, 4, 4, random_state=0),
    "rra": lambda s: find_discords_rra(s, 20, 4, 4, nr_strategy="none", num_discords=3),
}


@pytest.mark.parametrize("series", sorted(EXACT_REPEATS))
@pytest.mark.parametrize("name", sorted(ALL))
def test_empty_result_at_distance_zero_logs_one_line(name, series, caplog):
    """Ruling 29: every search logs one line when it stops below the tolerance, also when the
    result is empty because every NN distance is exactly 0.0. HOT-SAX logged nothing there
    before: its best-so-far started at 0.0, so no window was ever recorded."""
    with caplog.at_level(logging.INFO, logger="saxpy"):
        found = ALL[name](EXACT_REPEATS[series])
    records = [r for r in caplog.records if "DISCORD_TOLERANCE" in r.getMessage()]
    assert found == []
    assert len(records) == 1
    assert "stopped after 0 of 3 discords" in records[0].getMessage()


def test_tolerance_is_strict():
    """A distance equal to DISCORD_TOLERANCE is a discord; one just below is not."""
    from saxpy.discord import _below_tolerance

    assert not _below_tolerance(DISCORD_TOLERANCE, 0, 1, "test")
    assert _below_tolerance(np.nextafter(DISCORD_TOLERANCE, 0.0), 0, 1, "test")
