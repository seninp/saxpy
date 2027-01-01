"""SAX stack implementation."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("saxpy")
except PackageNotFoundError:  # package is not installed (e.g. running from a source checkout)
    __version__ = "0.0.0"

__author__ = "Pavel Senin <seninp@gmail.com>"

_EXPORTS = {
    "DISCORD_TOLERANCE": ("saxpy.discord", "DISCORD_TOLERANCE"),
    "GrammarRule": ("saxpy.repair", "GrammarRule"),
    "RRADiscord": ("saxpy.rra", "RRADiscord"),
    "RepairRule": ("saxpy.repair", "RepairRule"),
    "bags_to_tfidf": ("saxpy.saxvsm", "bags_to_tfidf"),
    "check_bag": ("saxpy.saxvsm", "check_bag"),
    "check_tfidf": ("saxpy.saxvsm", "check_tfidf"),
    "class_for_bag": ("saxpy.saxvsm", "class_for_bag"),
    "classify_manyseries": ("saxpy.saxvsm", "classify_manyseries"),
    "classify_series": ("saxpy.saxvsm", "classify_series"),
    "classification_accuracy": ("saxpy.saxvsm", "classification_accuracy"),
    "cosine_distance": ("saxpy.saxvsm", "cosine_distance"),
    "cosine_similarity": ("saxpy.saxvsm", "cosine_similarity"),
    "cuts_for_asize": ("saxpy.alphabet", "cuts_for_asize"),
    "cv_error": ("saxpy.saxvsm_optimize", "cv_error"),
    "ecg0606_path": ("saxpy.datasets", "ecg0606_path"),
    "find_discords_brute_force": ("saxpy.discord", "find_discords_brute_force"),
    "find_discords_hotsax": ("saxpy.hotsax", "find_discords_hotsax"),
    "find_discords_rra": ("saxpy.rra", "find_discords_rra"),
    "interpolate_nan": ("saxpy.impute", "interpolate_nan"),
    "load_ucr_data": ("saxpy.saxvsm", "load_ucr_data"),
    "manyseries_to_wordbag": ("saxpy.saxvsm", "manyseries_to_wordbag"),
    "optimize_parameters": ("saxpy.saxvsm_optimize", "optimize_parameters"),
    "paa": ("saxpy.paa", "paa"),
    "prepare_tfidf": ("saxpy.saxvsm", "prepare_tfidf"),
    "sax_by_chunking": ("saxpy.sax", "sax_by_chunking"),
    "sax_via_window": ("saxpy.sax", "sax_via_window"),
    "series_to_grammar": ("saxpy.rra", "series_to_grammar"),
    "series_to_wordbag": ("saxpy.saxvsm", "series_to_wordbag"),
    "str_to_repair_grammar": ("saxpy.repair", "str_to_repair_grammar"),
    "str_to_sequitur_grammar": ("saxpy.sequitur", "str_to_sequitur_grammar"),
    "train_tfidf": ("saxpy.saxvsm", "train_tfidf"),
    "ts_to_string": ("saxpy.sax", "ts_to_string"),
    "znorm": ("saxpy.znorm", "znorm"),
}

__all__ = list(_EXPORTS.keys())

# ``znorm`` and ``paa`` are also submodule names. Importing a submodule binds its name on
# the package, so after ``import saxpy.sax`` these two were modules, not the functions.
# Binding the functions here, after the submodules are loaded, keeps them functions; the
# modules stay reachable as ``sys.modules["saxpy.znorm"]`` and through ``from saxpy.znorm
# import ...``. Both modules need only NumPy.
from saxpy.paa import paa  # noqa: E402, F401
from saxpy.znorm import znorm  # noqa: E402, F401


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
