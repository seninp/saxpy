"""Testing the RePair grammar inference implementation.

saxpy substitutes a digram's occurrences left to right and breaks frequency ties on
the first (leftmost) occurrence. Java GI substitutes left to right too. The Java
grammars below come from GI 676fe03, before GI#35, which broke ties in hash order (as
GI 2.1.1 and jmotif-R 1.3.3 do), so exact grammars are compared with Java only on
inputs where no tie arises; elsewhere the tests check invariants (decompression
round-trip, no repeated digram in R0) and a naive reference.
"""

import os
import random
from collections import defaultdict

import numpy as np
import pytest

from saxpy.repair import RepairRule, str_to_repair_grammar

GOLDEN_SAX = os.path.join(os.path.dirname(__file__), "ecg_sax_string.txt")


def _decompress(grammar):
    """Recursively expand R0 back to the original terminal string."""
    s = grammar[0].rule_string
    while "R" in s:
        out = []
        for tok in s.split(" "):
            if tok.startswith("R") and tok[1:].isdigit() and int(tok[1:]) in grammar:
                rid = int(tok[1:])
                if rid != 0:
                    out.append(grammar[rid].expanded_rule_string)
                    continue
            out.append(tok)
        new_s = " ".join(out)
        if new_s == s:
            break
        s = new_s
    return s


def _r0_has_no_repeated_digram(grammar):
    toks = grammar[0].rule_string.split(" ")
    seen = set()
    for i in range(len(toks) - 1):
        d = (toks[i], toks[i + 1])
        if d in seen:
            return False
        # RePair only guarantees no digram occurs *more than once*; track all.
    # Count occurrences properly:
    from collections import Counter

    counts = Counter((toks[i], toks[i + 1]) for i in range(len(toks) - 1))
    return all(c <= 1 for c in counts.values())


def test_paper_grammar():
    """The documented golden grammar from the RePair paper / jmotif test.

    Input has an anomalous 'xxx' that no rule should absorb, so R0 surfaces it
    between two copies of the longest repeated pattern (R4)."""
    grammar = str_to_repair_grammar("abc abc cba cba bac xxx abc abc cba cba bac")
    assert grammar[0].rule_string == "R4 xxx R4"
    assert grammar[4].expanded_rule_string == "abc abc cba cba bac"


def test_decompression_roundtrip_paper():
    """Expanding R0 must reproduce the exact input (order-invariant oracle)."""
    s = "abc abc cba cba bac xxx abc abc cba cba bac"
    assert _decompress(str_to_repair_grammar(s)) == s


def test_decompression_roundtrip_ecg():
    """Round-trip on a long, realistic SAX string (2140 tokens, ~130 rules)."""
    with open(GOLDEN_SAX) as f:
        sax_string = f.read().strip()
    grammar = str_to_repair_grammar(sax_string)
    assert _decompress(grammar) == sax_string


def test_repair_termination_no_repeated_digram():
    """RePair's defining guarantee: no digram occurs more than once in R0."""
    with open(GOLDEN_SAX) as f:
        sax_string = f.read().strip()
    grammar = str_to_repair_grammar(sax_string)
    assert _r0_has_no_repeated_digram(grammar)


def test_every_rule_expands_to_at_least_two_tokens():
    """Every non-R0 rule comes from a digram, so it expands to >= 2 tokens."""
    with open(GOLDEN_SAX) as f:
        sax_string = f.read().strip()
    grammar = str_to_repair_grammar(sax_string)
    for rid, rule in grammar.items():
        if rid == 0:
            continue
        assert len(rule.expanded_rule_string.split(" ")) >= 2


def test_rule_intervals_match_expansion_length():
    """interval end - start equals the number of spaces in the expansion."""
    with open(GOLDEN_SAX) as f:
        sax_string = f.read().strip()
    grammar = str_to_repair_grammar(sax_string)
    for rid, rule in grammar.items():
        if rid == 0:
            continue
        spaces = rule.expanded_rule_string.count(" ")
        for start, end in rule.intervals:
            assert end - start == spaces


def test_grammar_is_deterministic():
    """The same input must yield the same grammar across runs (no hash-order
    dependence -- the reason new_digrams is insertion-ordered)."""
    with open(GOLDEN_SAX) as f:
        sax_string = f.read().strip()
    g1 = str_to_repair_grammar(sax_string)
    g2 = str_to_repair_grammar(sax_string)
    assert g1[0].rule_string == g2[0].rule_string
    sig1 = sorted(r.expanded_rule_string for i, r in g1.items() if i != 0)
    sig2 = sorted(r.expanded_rule_string for i, r in g2.items() if i != 0)
    assert sig1 == sig2


@pytest.mark.parametrize(
    "text,expected_r0",
    [
        ("a b a b", "R1 R1"),
        ("a a a a", "R1 R1"),
        ("a b c a b c", "R2 R2"),
        ("a b c d", "a b c d"),  # no repeats -> grammar is just R0
        ("a a a a a a a a", "R2 R2"),
    ],
)
def test_small_handcrafted_grammars(text, expected_r0):
    """Tie-free / minimal inputs whose top-level R0 structure is unambiguous."""
    grammar = str_to_repair_grammar(text)
    assert grammar[0].rule_string == expected_r0
    # Round-trip must hold regardless.
    assert _decompress(grammar) == text


def test_no_repeats_yields_only_r0():
    """A string with no repeated digram compresses to nothing but R0."""
    grammar = str_to_repair_grammar("a b c d e")
    assert len(grammar) == 1
    assert grammar[0].rule_string == "a b c d e"


def test_empty_input():
    """An empty string yields a degenerate single-R0 grammar, not a crash."""
    grammar = str_to_repair_grammar("")
    assert isinstance(grammar[0], RepairRule)
    assert len(grammar) == 1


def test_non_string_input_raises():
    with pytest.raises(TypeError):
        str_to_repair_grammar(["a", "b"])


# Left-to-right substitution (GI-26) and first-occurrence ties (GI-24). Before this
# change saxpy substituted right to left, so in an odd run it kept the last pair
# ('a a a' -> 'a R1') where Java GI keeps the first ('R1 a').


def _rules(grammar):
    return {
        rid: (r.expanded_rule_string, sorted(r.occurrences)) for rid, r in grammar.items() if rid
    }


@pytest.mark.parametrize(
    "text, r0, rules",
    [
        ("a a a", "R1 a", {1: ("a a", [0])}),
        ("a a a a", "R1 R1", {1: ("a a", [0, 2])}),
        ("a a a a a", "R1 R1 a", {1: ("a a", [0, 2])}),
        ("a b a b a b", "R2 R1", {1: ("a b", [0, 2, 4]), 2: ("a b a b", [0])}),
        (
            "c a a a b c a a a b",
            "R4 R4",
            {
                1: ("a a", [1, 6]),
                2: ("c a a", [0, 5]),
                3: ("c a a a", [0, 5]),
                4: ("c a a a b", [0, 5]),
            },
        ),
    ],
)
def test_overlapping_runs_substitute_left_to_right(text, r0, rules):
    """Java GI NewRepair gives these grammars (R0, expansions, occurrences)."""
    grammar = str_to_repair_grammar(text)
    assert grammar[0].rule_string == r0
    assert _rules(grammar) == rules
    # occurrences are recorded in substitution order, which is now left to right
    for rid, rule in grammar.items():
        if rid:
            assert rule.occurrences == sorted(rule.occurrences)


# Inputs on which no frequency tie arises, with the grammar Java GI (676fe03,
# RePairFactory.buildGrammar) builds for each: R0 and, per rule, the expansion and the
# sorted occurrences. saxpy before this change matched Java on none of these four.
_JAVA_GI_TIE_FREE = [
    (
        "b b b b b c a a a a a c a a e a a a a a a e",
        "R2 R2 b c R3 a c R4 R3 R4",
        "1|a a|6,8,12,15,17,19;2|b b|0,2;3|a a a a|6,15;4|a a e|12,19",
    ),
    (
        "a a a a c a a a a a a h a a a e b b b b b b h",
        "R3 c R3 R1 h R1 a e R4 R2 h",
        "1|a a|0,2,5,7,9,12;2|b b|16,18,20;3|a a a a|0,5;4|b b b b|16",
    ),
    (
        "b b b b b e a a a c b c a a a a a a g a a a a a d b d",
        "R2 R2 b e R1 a c b c R3 R1 g R3 a d b d",
        "1|a a|6,12,14,16,19,21;2|b b|0,2;3|a a a a|12,19",
    ),
    (
        "b b b b d b b b g a a a a d b b b b b b e a a a f",
        "R3 d R1 b g R2 R2 d R3 R1 e R2 a f",
        "1|b b|0,2,5,14,16,18;2|a a|9,11,21;3|b b b b|0,14",
    ),
]


@pytest.mark.parametrize("text, r0, java_rules", _JAVA_GI_TIE_FREE)
def test_grammar_equals_java_gi_without_ties(text, r0, java_rules):
    grammar = str_to_repair_grammar(text)
    assert grammar[0].rule_string == r0
    expected = {}
    for item in java_rules.split(";"):
        rid, expansion, occ = item.split("|")
        expected[int(rid)] = (expansion, [int(x) for x in occ.split(",")])
    assert _rules(grammar) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # 'a b' (first at 0) and 'b c' (first at 1) tie at 2; saxpy took 'b c' before
        ("a b c a b c", {1: ("a b", [0, 3]), 2: ("a b c", [0, 3])}),
        # once 'a a' is taken, 'x b' (first at 5) and 'b c' (first at 6) tie at 3
        ("a a a a a x b c x b c x b c", {1: ("a a", [0, 2]), 2: ("x b", [5, 8, 11])}),
    ],
)
def test_frequency_ties_break_on_first_occurrence(text, expected):
    rules = _rules(str_to_repair_grammar(text))
    assert {rid: rules[rid] for rid in expected} == expected


def test_rw300_seed152_tie_takes_first_occurrence():
    """jmotif-conformance rra_rw300_seed152_exact_tail (w 30, paa 4, a 4, EXACT).

    'abcd accd' and 'aacd abcd' tie at frequency 4 and overlap at token 92.
    'abcd accd' occurs first (token 38; 'aacd abcd' first at 42), so it becomes R1, as
    in jmotif-R. saxpy took 'aacd abcd' before, as GrammarViz does.
    """
    from saxpy.sax import sax_via_window

    ts = np.random.default_rng(152).standard_normal(300).cumsum()
    sax = sax_via_window(ts, 30, 4, 4, nr_strategy="exact", znorm_threshold=0.01)
    by_index = {i: w for w, idx in sax.items() for i in idx}
    grammar = str_to_repair_grammar(" ".join(by_index[i] for i in sorted(by_index)))
    assert _rules(grammar)[1] == ("abcd accd", [38, 66, 68, 92])
    later = [r for rid, r in _rules(grammar).items() if r[0] == "aacd abcd"]
    assert later == [("aacd abcd", [42, 44, 71])]


def _reference_repair(text):
    """Naive RePair: count every adjacent pair (overlaps included, as Java GI does), take
    the most frequent, ties on the leftmost occurrence, and substitute left to right."""
    seq = [(t, i) for i, t in enumerate(text.split(" "))]
    expansions, rules = {}, {}
    while True:
        where = defaultdict(list)
        for j in range(len(seq) - 1):
            where[(seq[j][0], seq[j + 1][0])].append(j)
        candidates = [(-len(v), v[0], d) for d, v in where.items() if len(v) > 1]
        if not candidates:
            break
        _, _, digram = min(candidates)
        rid = len(rules) + 1
        name = f"R{rid}"
        expansions[name] = " ".join(expansions.get(t, t) for t in digram)
        occ, out, j = [], [], 0
        while j < len(seq):
            if j + 1 < len(seq) and (seq[j][0], seq[j + 1][0]) == digram:
                out.append((name, seq[j][1]))
                occ.append(seq[j][1])
                j += 2
            else:
                out.append(seq[j])
                j += 1
        seq = out
        rules[rid] = (expansions[name], occ)
    return " ".join(t for t, _ in seq), rules


def _random_inputs():
    rng = random.Random(4242)
    for k in range(200):
        alphabet = "abcdef"[: rng.randint(2, 6)]
        tokens = [rng.choice(alphabet) for _ in range(rng.randint(2, 80))]
        if k % 4 == 0:  # plant runs of one token
            at = rng.randrange(len(tokens))
            tokens[at:at] = [tokens[at]] * rng.randint(2, 9)
        yield " ".join(tokens)


def test_grammar_matches_reference_and_expands_back():
    """On 200 random strings the grammar equals the naive reference, R0 expands back to
    the input, and every rule's expansion is the input at each of its occurrences."""
    with open(GOLDEN_SAX) as f:
        inputs = [*_random_inputs(), f.read().strip()]
    for text in inputs:
        grammar = str_to_repair_grammar(text)
        assert (grammar[0].rule_string, _rules(grammar)) == _reference_repair(text)
        assert _decompress(grammar) == text
        tokens = text.split(" ")
        for rid, rule in grammar.items():
            if rid:
                width = rule.expanded_rule_string.count(" ") + 1
                for occ in rule.occurrences:
                    assert " ".join(tokens[occ : occ + width]) == rule.expanded_rule_string
