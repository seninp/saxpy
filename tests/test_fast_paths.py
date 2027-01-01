"""The array code of PAA, z-normalization, letters and sliding windows: what pins leave out.

saxpy 2.2.0 ran PAA as a Python loop over the points of one series, looked letters up one
value at a time and converted one sliding window at a time. ``_paa_rows``, ``_znorm_rows``,
``ts_to_string`` and the all-windows path of ``sax_via_window`` (``"unidim"``,
``"independent"`` and ``"energy"``) do the same arithmetic on arrays. The bits and words of
those paths are pinned in ``test_pins_fast_paths.py``; the tests here check errors, which path
a call takes, and z-normalization against ``_znorm_univariate``.
"""

from pathlib import Path

import numpy as np
import pytest

import saxpy.sax as sax_module
from saxpy.paa import _paa2
from saxpy.sax import sax_via_window, ts_to_string
from saxpy.znorm import _znorm_rows, _znorm_univariate

# the 2.2.0 loops raised no warning; the array code must not either
pytestmark = pytest.mark.filterwarnings("error")

ECG = Path(__file__).resolve().parent.parent / "data" / "ecg0606_1.csv"

# --------------------------------------------------------------------------- helpers


def assert_same_bits(got, want, label=""):
    """Equal shape and equal bits; a failure names the first differing value in hex."""
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, f"{label}: shape {got.shape} != {want.shape}"
    differ = np.flatnonzero(got.ravel().view(np.uint64) != want.ravel().view(np.uint64))
    if differ.size:
        i = int(differ[0])
        g, w = float(got.ravel()[i]), float(want.ravel()[i])
        pytest.fail(f"{label}: {differ.size} values differ, first at {i}: {g.hex()} != {w.hex()}")


@pytest.fixture(scope="module")
def ecg():
    return np.genfromtxt(ECG, delimiter=",")


@pytest.fixture(scope="module")
def flat_stretches():
    """Sines around a constant run, a near-flat run (SD about 0.003) and a large offset."""
    t = np.arange(260.0)
    return np.concatenate(
        [
            np.sin(t / 7.0) + 3,
            np.full(130, 4.2),
            np.sin(t / 5.0),
            5 + 0.001 * (np.arange(130) % 8),
            8.3e13 + np.zeros(110),
            np.sin(t / 9.0) * 1e-3,
        ]
    )


# --------------------------------------------------------------------------- PAA


def test_paa2_returns_a_new_array():
    x = np.arange(12.0)
    for w in (12, 4, 5):
        assert not np.shares_memory(_paa2(x, w), x)


# --------------------------------------------------------------------------- letters


@pytest.mark.parametrize("to_string", [ts_to_string])
def test_ts_to_string_keeps_the_index_error(to_string):
    """Cuts without the leading -inf, or with more than 20 entries, give an index outside a-t."""
    with pytest.raises(ValueError, match="A wrong idx value supplied."):
        to_string([-5.0, 0.5], [0.0, 1.0])
    cuts21 = np.concatenate([[-np.inf], np.arange(20.0)])
    assert to_string([18.5], cuts21) == "t"  # index 19, the last letter
    with pytest.raises(ValueError, match="A wrong idx value supplied."):
        to_string([19.5], cuts21)  # index 20


# --------------------------------------------------------------------------- z-normalization


def test_znorm_rows_has_the_bits_of_znorm_univariate(flat_stretches):
    rng = np.random.default_rng(7)
    blocks = [
        np.cumsum(rng.normal(size=(60, 100)), axis=1),
        rng.normal(size=(60, 100)) * 1e-3,  # SD below the 0.01 threshold
        rng.normal(size=(60, 100)) * 0.01,  # SD on both sides of it
        1e13 + np.zeros((5, 100)),  # constant at a large offset: SD 0 by the two-pass formula
        8.3e13 + rng.normal(size=(20, 100)),
        # one-ulp steps at 1e15: the correction term sum(d)**2 / n is as large as sum(d**2)
        1e15 + 0.125 * rng.integers(0, 4, size=(200, 100)),
        rng.normal(size=(20, 100)) * 1e300,  # d * d overflows: SD inf or NaN
        np.lib.stride_tricks.sliding_window_view(flat_stretches, 100)[::7],
    ]
    for b, rows in enumerate(blocks):
        for threshold in (0.01, 1e-9, 0.5):
            out = _znorm_rows(rows, threshold)
            for i in range(len(rows)):
                assert_same_bits(
                    out[i], _znorm_univariate(rows[i], threshold), f"block {b} row {i}"
                )
    assert np.count_nonzero(_znorm_rows(blocks[5], 0.01).any(axis=1)) > 150  # mostly not flat


def test_a_row_with_sd_equal_to_the_threshold_is_normalized():
    """Flat means SD below the threshold; a row exactly at it is not flat."""
    rows = np.array([[-1.0, 1.0], [-2.0, 2.0], [3.0, 5.0], [7.5, 7.5]])  # SD 1, 2, 1, 0
    for threshold in (1.0, np.nextafter(1.0, 2.0), 2.0):
        out = _znorm_rows(rows, threshold)
        for i in range(len(rows)):
            assert_same_bits(out[i], _znorm_univariate(rows[i], threshold), f"row {i}")
    assert_same_bits(_znorm_rows(rows, 1.0)[0], [-1.0, 1.0])
    assert_same_bits(_znorm_rows(rows, np.nextafter(1.0, 2.0))[0], [0.0, 0.0])
    assert list(sax_via_window(np.tile([-1.0, 1.0], 10), 2, 2, 3, "none", 1.0)) == ["ac", "ca"]


# --------------------------------------------------------------------------- sliding window


def test_a_1d_series_is_converted_all_windows_together(ecg, monkeypatch):
    """The per-window code calls ``znorm`` once a window; the all-windows path never does.
    ``"repeat"`` and a 2-D column in ``"unidim"`` stay with the per-window code;
    non-float thresholds (``np.float32``, ``int``) are converted once with ``float()`` and
    take the all-windows path."""

    def per_window(*args, **kwargs):
        raise AssertionError("converted window by window")

    monkeypatch.setattr(sax_module, "znorm", per_window)
    series = ecg[:300]
    sax_via_window(series, 60, 5, 4)
    sax_via_window(series, np.int64(60), np.int8(5), 4)
    sax_via_window(series, 300, 5, 4)  # one window
    sax_via_window(series, 60, 5, 4, znorm_threshold=np.float64(0.01))
    sax_via_window(series, 60, 5, 4, znorm_threshold=np.float32(0.01))
    sax_via_window(series, 60, 5, 4, znorm_threshold=1)
    two = np.column_stack([series, series[::-1]])
    sax_via_window(two, 60, 5, 4, sax_type="independent")
    sax_via_window(two, 60, 5, 4, sax_type="independent", znorm_threshold=np.float32(0.01))
    sax_via_window(two, 60, 2, 4, sax_type="energy")
    sax_via_window(two, 60, 2, 4, sax_type="energy", znorm_threshold=1)
    for args, kwargs in (
        ((series.reshape(-1, 1), 60, 5, 4), {}),  # a column
        ((two, 60, 5, 4), {"sax_type": "repeat"}),
    ):
        with pytest.raises(AssertionError, match="window by window"):
            sax_via_window(*args, **kwargs)


@pytest.mark.parametrize(
    "threshold",
    [np.float32(0.01), np.float16(0.01), 1, np.int64(1)],
    ids=["float32", "float16", "int", "int64"],
)
def test_non_float_threshold_matches_float_conversion(ecg, threshold):
    """Any accepted threshold gives the exact result of ``float(threshold)``, including a
    window whose SD lies within float32 rounding below ``np.float32(0.01)``."""
    series = ecg[:300]
    assert dict(sax_via_window(series, 60, 5, 4, znorm_threshold=threshold)) == dict(
        sax_via_window(series, 60, 5, 4, znorm_threshold=float(threshold))
    )
    boundary = np.tile([0.0099999995, -0.0099999995], 4)
    assert dict(sax_via_window(boundary, 4, 4, 4, "none", threshold)) == dict(
        sax_via_window(boundary, 4, 4, 4, "none", float(threshold))
    )


def test_a_float32_threshold_at_its_boundary_gives_a_flat_column_window():
    """A column takes the per-window code. Its windows have SD 0.0099999995, within float32
    rounding below ``np.float32(0.01)``: flat after ``float()``, as under NumPy 1.x."""
    column = np.tile([0.0099999995, -0.0099999995], 4).reshape(-1, 1)
    assert dict(sax_via_window(column, 4, 4, 4, "none", np.float32(0.01))) == {
        "cccc": [0, 1, 2, 3, 4]
    }


def test_column_vector_unidim_matches_1d(ecg):
    """The (n, 1) column-vector unidim path runs per-window and must match 1-D words."""
    series = ecg[:300]
    assert dict(sax_via_window(series.reshape(-1, 1), 60, 5, 4)) == dict(
        sax_via_window(series, 60, 5, 4)
    )


def test_multidimensional_modes_keep_their_errors(ecg, flat_stretches):
    series = np.column_stack([ecg[:100], ecg[900:1000], flat_stretches[150:250]])
    with pytest.raises(ValueError, match="PAA segment size cannot exceed the series length"):
        sax_via_window(series, 5, 4, 3, sax_type="energy")  # more segments than dimensions
    for sax_type in ("energy", "independent"):
        with pytest.raises(ValueError, match="PAA segment size must be a positive integer"):
            sax_via_window(series, 5, 0, 3, sax_type=sax_type)
    with pytest.raises(ValueError, match="PAA size cannot be greater than the window size"):
        sax_via_window(series, 5, 6, 3, sax_type="independent")
    for sax_type in ("energy", "independent"):
        with pytest.raises(ValueError, match="Must pass a multidimensional time-series"):
            sax_via_window(series[:, 0], 5, 2, 3, sax_type=sax_type)
        with pytest.raises(ValueError, match="win_size cannot exceed the series length"):
            sax_via_window(series, 101, 2, 3, sax_type=sax_type)  # no window (issue #67)
