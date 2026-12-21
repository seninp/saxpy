import doctest
import importlib
import warnings

from sklearn.exceptions import ConvergenceWarning

# saxpy.paa and saxpy.znorm are the functions, so the modules come from importlib
alphabet, impute, paa, repair, sax, sequitur, znorm = (
    importlib.import_module(f"saxpy.{name}")
    for name in ("alphabet", "impute", "paa", "repair", "sax", "sequitur", "znorm")
)


def run_doctests(module):
    """Helper to run doctests on a module and fail if any fail."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Number of distinct clusters",
            category=ConvergenceWarning,
            module=r"^sklearn(\.|$)",
        )
        failures, _ = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert failures == 0, f"Doctests failed in {module.__name__}"


def test_alphabet_doctests():
    """Test alphabet module doctests."""
    run_doctests(alphabet)


def test_paa_doctests():
    """Test PAA module doctests."""
    run_doctests(paa)


def test_sax_doctests():
    """Test SAX module doctests."""
    run_doctests(sax)


def test_znorm_doctests():
    """Test Z-norm module doctests."""
    run_doctests(znorm)


def test_impute_doctests():
    """Test NaN imputation module doctests."""
    run_doctests(impute)


def test_repair_doctests():
    """Test RePair module doctests."""
    run_doctests(repair)


def test_sequitur_doctests():
    """Test Sequitur module doctests."""
    run_doctests(sequitur)
