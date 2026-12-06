"""Testing znorm implementation."""

import importlib

import numpy as np
import pytest
from numpy import array, mean, std

znorm = importlib.import_module("saxpy.znorm")  # saxpy.znorm is the function


def test_znorm():
    """Test the znorm implementation."""
    # test std is 1 and mean is 0
    ts = array([-1.0, -2.0, -1.0, 0.0, 2.0, 1.0, 1.0, 0.0])
    z_thrsh = 0.001
    x_scaled = [x / 100.0 for x in ts]
    # rel 1e-6: numpy's std and mean of the output round differently from znorm's sums.
    assert pytest.approx(1.0, 0.000001) == std(znorm.znorm(x_scaled, z_thrsh))
    assert pytest.approx(0.0, 0.000001) == mean(znorm.znorm(x_scaled, z_thrsh))

    # below a high threshold the series becomes zeros (jmotif-sax convention)
    ts = array([-0.1, -0.2, 0.2, 0.1])
    z_thrsh = 0.5
    assert np.array_equal(znorm.znorm(ts, z_thrsh), np.zeros(4))


def test_znorm_column_vector():
    """Regression (audit #5): a 2-D univariate (n, 1) column vector must
    z-normalize, not crash. The old np.cov(..., rowvar=True) on (n, 1) returned
    an (n, n) matrix, making the scalar threshold test raise "truth value of an
    array ... is ambiguous". A column vector must give the same result as its
    1-D form.
    """
    col = znorm.znorm(array([[1.0], [2.0], [3.0]]))
    assert col.shape == (3, 1)
    assert np.allclose(col.ravel(), znorm.znorm(array([1.0, 2.0, 3.0])))


# Below the z-normalization threshold saxpy returns zeros, as jmotif-sax
# TSProcessor.znorm does (PY-26, CONF-25, SAX-26). Until this fix saxpy returned the
# centred window, so flat windows took letters from the sign of rounding noise.


@pytest.mark.parametrize(
    "window",
    [
        [5.0] * 6,
        [7.7] * 10,  # centring left -9.8e-15, which a = 4 read as 'b'
        [1e6] * 10,
        [0.001 * i for i in range(8)],  # ramp, SD 0.0023
        list(5 + 0.005 * np.sin(np.arange(100) / 8.0)),  # SD 0.0035
    ],
)
def test_znorm_flat_window_is_zeros(window):
    out = znorm.znorm(window, 0.01)
    assert out.dtype == float
    assert np.array_equal(out, np.zeros(len(window)))


@pytest.mark.parametrize("alphabet, letter", [(3, "b"), (4, "c"), (5, "c"), (8, "e")])
def test_flat_window_gets_middle_letter(alphabet, letter):
    """Zero lies on the middle cut for an even alphabet and maps to the letter above it."""
    from saxpy.sax import sax_by_chunking

    for window in ([7.7] * 8, [0.001 * i for i in range(8)]):
        assert sax_by_chunking(window, 4, alphabet, 0.01) == letter * 4


def test_znorm_just_above_threshold_is_unchanged():
    """A window whose SD is just above the threshold is scaled as before."""
    k = np.arange(10, dtype=float)
    window = 3.0 + k * (0.0101 / np.std(k))
    out = znorm.znorm(window, 0.01)
    # The tolerances allow for numpy's mean, std and division rounding differently from
    # znorm's sequential sums; the test is about scaling, not bits.
    assert pytest.approx(0.0, abs=1e-12) == mean(out)
    assert pytest.approx(1.0, rel=1e-9) == std(out)
    assert np.allclose(out, (window - window.mean()) / window.std(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "window",
    [
        [1.0, np.nan, 2.0],
        [np.nan] * 4,
        [1.0, np.inf, 2.0],
        [-np.inf, 1.0, 2.0],
        [np.inf, np.inf],
        [-np.inf, np.inf, 0.0],
    ],
)
def test_znorm_nan_or_inf_window_is_zeros(window):
    """A NaN SD counts as below the threshold, as in jmotif-sax (!(sd >= t))."""
    assert np.array_equal(znorm.znorm(window, 0.01), np.zeros(len(window)))


def test_znorm_multidim_flat_and_nan_columns_are_zeros():
    x = np.column_stack([[1.0, 2.0, 3.0, 4.0], [5.0] * 4, [1.0, np.nan, 2.0, 3.0]])
    out = znorm.znorm(x, 0.01)
    assert np.allclose(out[:, 0], znorm.znorm(x[:, 0]))
    assert np.array_equal(out[:, 1:], np.zeros((4, 2)))


def test_rra_span_znorm_flat_is_zeros():
    """RRA's own z-normalization follows the same rule, at full length and after PAA."""
    from saxpy.rra import _fast_znorm, _span_znorm

    series = np.array([7.7] * 20 + [np.nan] * 5)
    assert np.array_equal(_fast_znorm(series[:20], 0.01), np.zeros(20))
    assert np.array_equal(_span_znorm(series, 0, 20, 8, 0.01, None), np.zeros(8))
    assert np.array_equal(_fast_znorm(series[15:], 0.01), np.zeros(10))


def test_discords_compare_flat_windows_as_zeros():
    """Brute force and HOT-SAX see two near-flat plateaus as zero vectors.

    Every window inside either plateau then matches another at distance 0, and a window
    that straddles the step is at distance about sqrt(w) from them. The straddling
    windows are near-ties that rounding decides; jmotif-sax (SAX#45, e66ecee) brute
    force and HOT-SAX give 32 at 3.16227766016838 on this series, and so does saxpy with
    the same arithmetic. Before the fix the noise was centred, not zeroed, and the top
    discord was (34, 3.16214).
    """
    from saxpy.discord import find_discords_brute_force
    from saxpy.hotsax import find_discords_hotsax

    rng = np.random.default_rng(777)
    series = np.concatenate(
        [5 + 1e-4 * rng.standard_normal(40), 2 + 1e-4 * rng.standard_normal(40)]
    )
    for pos, dist in (
        find_discords_brute_force(series, 10, 1)[0],
        find_discords_hotsax(series, 10, 1, 4, 4, random_state=0)[0],
    ):
        assert pos == 32
        # abs 1e-12: the literal is jmotif-sax's printed distance; saxpy's equals its bits on
        # x86-64, and the test is about the position.
        assert dist == pytest.approx(3.16227766016838, abs=1e-12)


@pytest.mark.parametrize("level", [83137397619541.31, 925018218870561.9, 6.1746800769073016e16])
def test_znorm_constant_at_large_offset_is_zeros(level):
    """The corrected two-pass SD (as in jmotif-sax) is 0 for a constant window at any
    offset. With sum(d**2) / n alone the rounding error of the mean left an SD above the
    threshold, and these windows coded 'aaaaa' or 'ddddd' instead of 'ccccc'."""
    from saxpy.sax import sax_by_chunking

    assert np.array_equal(znorm.znorm([level] * 10, 0.01), np.zeros(10))
    assert sax_by_chunking([level] * 10, 5, 4, 0.01) == "ccccc"


@pytest.mark.parametrize("window, threshold", [([-0.01, 0.01], 0.01), ([2.5, 3.5], 0.5)])
def test_znorm_sd_equal_to_threshold_is_scaled(window, threshold):
    """The test is sd >= threshold: a window whose SD is exactly the threshold is
    scaled, not zeroed."""
    assert np.array_equal(znorm.znorm(window, threshold), np.array([-1.0, 1.0]))


# Windows found by mutation testing: each catches one change to the z-normalization
# arithmetic that the other tests let through.

_JAVA_ARITHMETIC_WINDOWS = [
    # RRA span normalization must use znorm's arithmetic: NumPy's pairwise mean gives a
    # different last bit here (kills a _fast_znorm reverted to np.mean / np.dot).
    ([123.39, 123.41000000000001] * 5, 0.01),
    # SD within an ulp of the threshold: math.sqrt, not var ** 0.5, decides as Java does.
    ([-0.49999999999999994, 0.49999999999999994] * 3, 0.5),
    # A multi-dimensional column must use the univariate arithmetic, not np.mean / np.std.
    ([-0.010000000000000005, 0.010000000000000005] * 5, 0.01),
    # Constant at a large offset: zeros on every path.
    ([83137397619541.31] * 10, 0.01),
]


@pytest.mark.parametrize("window, threshold", _JAVA_ARITHMETIC_WINDOWS)
def test_every_znorm_path_uses_the_java_arithmetic(window, threshold):
    """znorm, RRA's _fast_znorm and column 0 of a 2-D window give the same bytes, and
    those bytes are jmotif-sax TSProcessor.znorm's (computed here the way Java does)."""
    import math

    from saxpy.rra import _fast_znorm

    n = len(window)
    mean = 0.0
    for v in window:
        mean += v
    mean /= n
    ss = sd_sum = 0.0
    for v in window:
        ss += (v - mean) * (v - mean)
        sd_sum += v - mean
    sd = math.sqrt(max(0.0, (ss - sd_sum * sd_sum / n) / n))
    java = np.zeros(n) if not sd >= threshold else np.array([(v - mean) / sd for v in window])

    x = np.array(window)
    assert znorm.znorm(x, threshold).tobytes() == java.tobytes()
    assert _fast_znorm(x, threshold).tobytes() == java.tobytes()
    two_d = znorm.znorm(np.column_stack([x, x[::-1]]), threshold)
    assert np.ascontiguousarray(two_d[:, 0]).tobytes() == java.tobytes()
