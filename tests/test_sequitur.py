"""Testing the Sequitur grammar inference and RRA on a Sequitur grammar.

The expected values come from the Java implementations, never from saxpy.
"""

import inspect
import os
import re
import sys

import numpy as np
import pytest

from saxpy import GrammarRule, find_discords_rra, str_to_sequitur_grammar

ECG = os.path.join(os.path.dirname(__file__), os.pardir, "data", "ecg0606_1.csv")


def _ecg():
    return np.genfromtxt(ECG, delimiter=",")


# jmotif-gi 0ecbc12 (its Sequitur sources are those of 2.2.0), 2026-12-21:
# SequiturFactory.runSequitur(text).toGrammarRulesData(). A row is the input, R0's rule string
# and, in rule-number order, each rule's rule string, expansion and occurrences. The strings
# are without jmotif-gi's trailing space.
GOLDEN = [
    (
        "a b c d b c a b c d b c",
        "R1 R1",
        [("a R2 d R2", "a b c d b c", [0, 6]), ("b c", "b c", [1, 4, 7, 10])],
    ),
    # R2's first symbol is R1, which R0 names too, so R1 stays a rule
    ("a a a a b a a b", "R1 R2 R2", [("a a", "a a", [0, 2, 5]), ("R1 b", "a a b", [2, 5])]),
    # the last token makes two matches; the rule of the first then takes a rule's body
    (
        "a a b b a b b a a b b",
        "R1 R2 R1",
        [("a R2", "a a b b", [0, 7]), ("a b b", "a b b", [1, 4, 8])],
    ),
    # numbers are breadth first: depth first, R3's ``a b`` would come before R2's ``a a``
    (
        "a b b a b b a a a b a a a a a b a a a b b a b b",
        "R1 R2 R2 R1",
        [
            ("R3 R3", "a b b a b b", [0, 18]),
            ("R4 R5 R4", "a a a b a a", [6, 12]),
            ("R5 b", "a b b", [0, 3, 18, 21]),
            ("a a", "a a", [6, 10, 12, 16]),
            ("a b", "a b", [0, 3, 8, 14, 18, 21]),
        ],
    ),
    # the digram ``b a`` in both rules (GI#56)
    ("a b a a b a b a", "R1 R1 b a", [("a b a", "a b a", [0, 3])]),
    ("c c c a c a b b c c", "R1 R2 R2 b b R1", [("c c", "c c", [0, 8]), ("c a", "c a", [2, 4])]),
    (
        "a b a a a b b b a a a",
        "R1 R2 R1 b b R2 a",
        [("a b", "a b", [0, 4]), ("a a", "a a", [2, 8])],
    ),
    ("", "", []),
]


@pytest.mark.parametrize("text, r0, rules", GOLDEN)
def test_grammar_is_the_one_of_jmotif_gi(text, r0, rules):
    """R0 is reported as RePair's R0; a rule's intervals follow from its occurrences and the
    number of words in its expansion."""
    n_tokens = len(text.split())
    expected = [GrammarRule(0, r0, text + " ", [-1], [(0, n_tokens)])]
    for rule_string, expansion, occurrences in rules:
        intervals = [(o, o + expansion.count(" ")) for o in occurrences]
        expected.append(GrammarRule(len(expected), rule_string, expansion, occurrences, intervals))
    assert list(str_to_sequitur_grammar(text).items()) == list(enumerate(expected))


# GrammarViz 2d00ae8 with jmotif-gi 2.2.0, 2026-12-21: SequiturFactory.series2SequiturRules,
# RRAIntervalBuilder.buildFromGrammarRules and RRAImplementation.series2RRAAnomalies with
# PAA 4, alphabet 4, EXACT, threshold 0.01, 2 discords, Random(0). A discord is its rule, start,
# end and distance. The walk is jmotif-conformance's rw300_seed152.csv.
@pytest.mark.parametrize(
    "series, win_size, expected",
    [
        (
            _ecg,
            100,
            [(5, 419, 524, 0.09949232590865081), (47, 1715, 1874, 0.05121151890025618)],
        ),
        (
            lambda: np.random.default_rng(152).standard_normal(300).cumsum(),
            20,
            [(8, 51, 72, 0.19514458200493415), (8, 278, 300, 0.19514458200493415)],
        ),
    ],
    ids=["ecg0606", "rw300_seed152"],
)
def test_rra_on_a_sequitur_grammar_gives_the_discords_of_grammarviz(series, win_size, expected):
    found = find_discords_rra(series(), win_size, 4, 4, nr_strategy="exact", grammar="sequitur")
    assert [(d.rule_id, d.start, d.end) for d in found] == [e[:3] for e in expected]
    assert all(abs(d.nn_distance - e[3]) <= 1e-12 for d, e in zip(found, expected, strict=True))


def test_arguments_are_checked():
    # grammar is checked last, after the SAX arguments
    with pytest.raises(ValueError, match="PAA segment size"):
        find_discords_rra(_ecg(), 100, paa_size=0, grammar="x")
    one, two = np.array(["sequitur"]), np.array(["sequitur", "repair"])
    for grammar in ("Sequitur", "Repair", None, one, two):
        with pytest.raises(ValueError, match="grammar must be one of"):
            find_discords_rra(_ecg(), 100, grammar=grammar)
    walk = np.random.default_rng(152).standard_normal(300).cumsum()
    found = find_discords_rra(walk, 20, 4, 4, grammar=np.str_("sequitur"))
    assert found == find_discords_rra(walk, 20, 4, 4, grammar="sequitur")
    with pytest.raises(TypeError, match="Sequitur input must be a string"):
        str_to_sequitur_grammar(None)
    # jmotif-gi 0ecbc12 (GIUtils.checkTokens) throws an IllegalArgumentException that names
    # the same token and position for each of these
    for text, position in (
        ("R1 a", 0),
        ("aRb c", 0),
        ("a$ b", 0),
        ("a\\b c", 0),
        ("0100000 a", 0),
        ("a a +100000", 2),
    ):
        token = text.split(" ")[position]
        message = re.escape(f"token {token!r} at position {position} is reserved")
        with pytest.raises(ValueError, match=message):
            str_to_sequitur_grammar(text)
    # jmotif-gi infers R0 alone from each of these
    for text in ("099999 a", "100000x a", "-100000 a", "r1 a"):
        assert len(str_to_sequitur_grammar(text)) == 1


def test_a_deep_rule_hierarchy_needs_no_recursion():
    """``t0 ... t99``, then ``t0 ... t98``, and so on down to ``t0 t1``: 5,049 tokens. In
    jmotif-gi's grammar (0ecbc12) R0 names R1 first, R1 is ``R2 t98``, R2 is ``R3 t97``, and
    so on down to R98, ``t0 t1``: a walk that recursed would go 98 deep."""
    text = " ".join(f"t{i}" for last in range(99, 0, -1) for i in range(last + 1))
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 50)
    try:
        grammar = str_to_sequitur_grammar(text)
    finally:
        sys.setrecursionlimit(limit)
    assert len(grammar) == 99
    assert grammar[1].rule_string == "R2 t98"


def test_sequitur_ignores_extra_spaces():
    """Issue #69: repeated, leading or trailing spaces do not become empty tokens."""
    assert str_to_sequitur_grammar("a  b a  b") == str_to_sequitur_grammar("a b a b")
    assert str_to_sequitur_grammar("  a b a b  ") == str_to_sequitur_grammar("a b a b")
    assert str_to_sequitur_grammar("   ") == {0: GrammarRule(0, "", " ", [-1], [(0, 0)])}
    assert len(str_to_sequitur_grammar("a\tb a\tb")) == 1  # a tab is part of a token
    # the position in the message counts tokens; 2.5.0 counted the empty pieces (4)
    with pytest.raises(ValueError, match=re.escape("token 'R1' at position 1 is reserved")):
        str_to_sequitur_grammar("  a  R1")
