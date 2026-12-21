"""Testing znorm implementation."""

import importlib

import numpy as np
import pytest
from numpy import array

from saxpy.sax import sax_via_window

znorm = importlib.import_module("saxpy.znorm")  # saxpy.znorm is the function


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


def test_znorm_multidim_flat_and_nan_columns_are_zeros():
    x = np.column_stack([[1.0, 2.0, 3.0, 4.0], [5.0] * 4, [1.0, np.nan, 2.0, 3.0]])
    out = znorm.znorm(x, 0.01)
    assert np.allclose(out[:, 0], znorm.znorm(x[:, 0]))
    assert np.array_equal(out[:, 1:], np.zeros((4, 2)))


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


def test_znorm_default_threshold_is_one_hundredth():
    assert znorm.znorm([0.0, 0.01]).tolist() == [0.0, 0.0]  # SD 0.005: flat
    assert znorm.znorm([0.0, 0.03]).tolist() == [-1.0, 1.0]  # SD 0.015: scaled


@pytest.mark.parametrize(("scale", "raises"), [(1e-140, False), (1e-150, False), (1e-160, True)])
def test_under_a_callers_seterr_only_an_underflow_in_d_times_d_raises(scale, raises):
    """An underflow in the mean or the variance is not an error; one in ``d * d`` is."""
    series = np.sin(np.arange(40.0)) * scale
    with np.errstate(all="ignore"):
        want = sax_via_window(series, 7, 3, 3, "none")
    with np.errstate(all="raise"):
        if raises:
            with pytest.raises(FloatingPointError, match="underflow"):
                sax_via_window(series, 7, 3, 3, "none")
            with pytest.raises(FloatingPointError, match="underflow"):
                znorm.znorm(series[:7])
        else:
            got = sax_via_window(series, 7, 3, 3, "none")
            assert [(w, list(p)) for w, p in got.items()] == [(w, list(p)) for w, p in want.items()]
