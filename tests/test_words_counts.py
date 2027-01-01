"""``check_bag`` and ``check_tfidf``: non-empty ASCII ``str`` words, non-negative ``int`` counts."""

import re

import numpy as np
import pytest

import saxpy
from saxpy.saxvsm import bags_to_tfidf, check_bag, check_tfidf, prepare_tfidf

BAD_WORDS = [
    pytest.param("a\u0080", id="not_ascii"),
    pytest.param(np.str_("aa"), id="np_str"),
    pytest.param("", id="empty"),
    pytest.param(b"aa", id="bytes"),
    pytest.param(1, id="int"),
]
BAD_COUNTS = [
    pytest.param(-1, id="negative"),
    pytest.param(1.5, id="float"),
    pytest.param(True, id="bool"),
    pytest.param(np.int64(3), id="np_int64"),
    pytest.param("3", id="str"),
]


def model(word):
    return {"classes": ["c1", "c2"], "vectors": {"zz": [1.0, 0.0], word: [0.0, 1.0]}}


def test_good_bags_and_models_pass():
    assert saxpy.check_bag is check_bag
    assert saxpy.check_tfidf is check_tfidf
    empty_bag = {}
    assert check_bag(empty_bag) is empty_bag
    bag = {"aa": 3, "bb": 0, "\x7f": 1}
    assert check_bag(bag) is bag
    tfidf = bags_to_tfidf({"c1": {"aa": 2, "bb": 1}, "c2": {"bb": 1, "cc": 2}})
    assert check_tfidf(tfidf) is tfidf
    prep = prepare_tfidf(tfidf)
    assert check_tfidf(prep) is prep
    empty_model = {"classes": [], "vectors": {}}
    assert check_tfidf(empty_model) is empty_model


@pytest.mark.parametrize("word", BAD_WORDS)
@pytest.mark.parametrize("first", [True, False], ids=["first", "last"])
def test_a_bad_word_is_an_error(word, first):
    bag = {word: 2, "bb": 1} if first else {"bb": 1, word: 2}
    bag_msg = rf"^bag words must be non-empty ASCII str, got {re.escape(repr(word))}$"
    with pytest.raises(ValueError, match=bag_msg):
        check_bag(bag)
    tfidf = model(word)
    if first:
        tfidf["vectors"] = dict(reversed(tfidf["vectors"].items()))
    tfidf_msg = rf"^tfidf words must be non-empty ASCII str, got {re.escape(repr(word))}$"
    with pytest.raises(ValueError, match=tfidf_msg):
        check_tfidf(tfidf)
    if type(word) is str:
        with pytest.raises(ValueError, match=tfidf_msg):
            check_tfidf(prepare_tfidf(tfidf))


@pytest.mark.parametrize("count", BAD_COUNTS)
@pytest.mark.parametrize("first", [True, False], ids=["first", "last"])
def test_a_bad_count_is_an_error(count, first):
    bag = {"aa": count, "bb": 1} if first else {"bb": 1, "aa": count}
    msg = rf"^bag counts must be non-negative int, got {re.escape(repr(count))}$"
    with pytest.raises(ValueError, match=msg):
        check_bag(bag)


def test_first_bad_item_is_named():
    with pytest.raises(ValueError, match=r"^bag words must be non-empty ASCII str, got ''$"):
        check_bag({"aa": 1, "": 2, "a\u0080": 3})
    with pytest.raises(
        ValueError, match=r"^tfidf words must be non-empty ASCII str, got 'a\\x80'$"
    ):
        check_tfidf({"classes": ["c1"], "vectors": {"aa": [1.0], "a\u0080": [1.0], "": [1.0]}})
    with pytest.raises(ValueError, match=r"^bag counts must be non-negative int, got -2$"):
        check_bag({"aa": 1, "bb": -2, "cc": "3"})
    with pytest.raises(ValueError, match=r"^bag counts must be non-negative int, got '3'$"):
        check_bag({"aa": 1, "bb": "3", "cc": -2})
    with pytest.raises(ValueError, match="^bag words must be non-empty ASCII str, got '\u00e9'$"):
        check_bag({"abc": -1, "\u00e9": 1})
