"""Tests for ``saxpy.series_to_grammar`` and its shared path with ``find_discords_rra``."""

import numpy as np
import pytest

from saxpy import (
    GrammarRule,
    ecg0606_path,
    find_discords_rra,
    sax_via_window,
    series_to_grammar,
    str_to_repair_grammar,
    str_to_sequitur_grammar,
)

ECG = np.genfromtxt(ecg0606_path(), delimiter=",")
WALK = np.random.default_rng(42).standard_normal(200).cumsum()
_T = np.linspace(0, 10 * np.pi, 180)
WAVE = np.sin(_T) + 0.3 * np.cos(2.3 * _T)

SERIES = {
    "walk": (WALK, 20, 3, 3),
    "wave": (WAVE, 20, 3, 3),
    "ecg0606": (ECG, 100, 4, 4),
}
NR_STRATEGIES = ("none", "exact", "mindist")
GRAMMARS = ("repair", "sequitur")


def _without_spans(grammar):
    return {
        rid: GrammarRule(
            r.rule_id, r.rule_string, r.expanded_rule_string, r.occurrences, r.intervals
        )
        for rid, r in grammar.items()
    }


def _expected_from_sax_via_window(
    series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold, grammar
):
    """Build the string-function grammar and run-end spans independently from sax_via_window."""
    sax_map = sax_via_window(
        series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold
    )
    by_pos = {p: word for word, positions in sax_map.items() for p in positions}
    positions = sorted(by_pos)
    sax_str = " ".join(by_pos[p] for p in positions)
    infer = str_to_sequitur_grammar if grammar == "sequitur" else str_to_repair_grammar
    ref = infer(sax_str)
    n = len(series)
    spans_by_rule = {0: []}
    for rid, rule in ref.items():
        if rid == 0:
            continue
        spans_by_rule[rid] = [
            (
                positions[t_start],
                (positions[t_end + 1] - 1 if t_end + 1 < len(positions) else n - win_size)
                + win_size,
            )
            for t_start, t_end in rule.intervals
        ]
    return ref, spans_by_rule


MATCH_CASES = [
    pytest.param(name, nr, g, 0.01, id=f"{g}-{nr}-{name}")
    for g in GRAMMARS
    for nr in NR_STRATEGIES
    for name in SERIES
] + [
    # At 0.1 the ecg0606 grammar and the kept windows differ from those at 0.01.
    pytest.param("ecg0606", "exact", "repair", 0.1, id="repair-exact-ecg0606-threshold-0.1"),
]


@pytest.mark.parametrize("series_name, nr_strategy, grammar, znorm_threshold", MATCH_CASES)
def test_matches_string_grammar_and_spans(series_name, nr_strategy, grammar, znorm_threshold):
    series, win_size, paa_size, alphabet_size = SERIES[series_name]
    got = series_to_grammar(
        series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold, grammar
    )
    ref, expected_spans = _expected_from_sax_via_window(
        series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold, grammar
    )
    assert -1 not in got
    assert list(got) == list(ref)
    assert _without_spans(got) == ref
    assert all(r.spans == [] for r in ref.values())
    assert got[0].spans == []
    for rid, rule in got.items():
        assert rule.spans == expected_spans[rid]
        assert all(type(s) is int and type(e) is int for s, e in rule.spans)


@pytest.mark.parametrize(
    "args, ref_args",
    [
        pytest.param(
            (WALK, 20, 3, 3, None, 0.01, "repair"),
            (WALK, 20, 3, 3, "none", 0.01, "repair"),
            id="nr_none",
        ),
        pytest.param(
            (WALK, np.uint64(20), 3, 3, "exact", 0.01, "repair"),
            (WALK, 20, 3, 3, "exact", 0.01, "repair"),
            id="numpy_uint64_win",
        ),
        pytest.param(
            (np.where(np.arange(len(WALK)) == 50, np.nan, WALK), 20, 3, 3, "exact", 0.01, "repair"),
            (
                np.where(
                    np.arange(len(WALK)) == 50,
                    WALK[49] + (WALK[51] - WALK[49]) * 1.0 / 2.0,
                    WALK,
                ),
                20,
                3,
                3,
                "exact",
                0.01,
                "repair",
            ),
            id="nan_imputed",
        ),
    ],
)
def test_input_coercions_match_canonical_form(args, ref_args):
    got = series_to_grammar(*args)
    ref = series_to_grammar(*ref_args)
    assert got == ref
    assert all(type(s) is int and type(e) is int for r in got.values() for s, e in r.spans)


GUARD_CASES = [
    pytest.param(
        (np.array([np.inf, 1.0]), 0),
        {"znorm_threshold": 0, "grammar": "bad"},
        ValueError,
        "znorm_threshold must be finite and > 0, got 0",
        id="threshold-before-impute",
    ),
    pytest.param(
        (np.array([np.inf, 1.0, 2.0]), 0),
        {"grammar": "bad"},
        ValueError,
        "series must be finite, got Inf at index 0",
        id="impute-before-win_size",
    ),
    pytest.param(
        (WALK, 0),
        {"paa_size": 0, "grammar": "bad"},
        ValueError,
        "win_size must be a positive integer.",
        id="win_size-zero-before-sax",
    ),
    pytest.param(
        (WALK, True),
        {"paa_size": 0, "grammar": "bad"},
        ValueError,
        "win_size must be a positive integer.",
        id="win_size-bool",
    ),
    pytest.param(
        (WALK, len(WALK) + 1),
        {"nr_strategy": "EXACT", "grammar": "bad"},
        ValueError,
        "win_size cannot exceed the series length.",
        id="win_size-over-len",
    ),
    pytest.param(
        (WALK, 20),
        {"nr_strategy": "EXACT", "grammar": "bad"},
        ValueError,
        "nr_strategy must be one of 'exact', 'mindist', 'none' or None, got 'EXACT'",
        id="nr_strategy-before-grammar",
    ),
    pytest.param(
        (WALK, 20),
        {"paa_size": 0, "grammar": "bad"},
        ValueError,
        "PAA segment size must be a positive integer.",
        id="paa_size-before-grammar",
    ),
    pytest.param(
        (WALK, 20),
        {"alphabet_size": 1},
        ValueError,
        "alphabet_size must be >= 2",
        id="alphabet_size",
    ),
    pytest.param(
        (WALK, 20),
        {"grammar": "Repair"},
        ValueError,
        "grammar must be one of 'repair', 'sequitur', got 'Repair'",
        id="grammar-invalid",
    ),
]


@pytest.mark.parametrize("args, kwargs, exc_type, message", GUARD_CASES)
def test_shared_guards_match_find_discords_rra(args, kwargs, exc_type, message):
    for f in (find_discords_rra, series_to_grammar):
        with pytest.raises(exc_type) as exc:
            f(*args, **kwargs)
        assert (type(exc.value), str(exc.value)) == (exc_type, message)


ECG_PINS = [
    (
        "repair",
        "none",
        "repair none rules=195 rule=1 count=88 spans=121-222,123-224,125-226 expanded=cbcb cbcb",
    ),
    (
        "repair",
        "exact",
        "repair exact rules=67 rule=1 count=25 spans=75-181,132-234,223-329 expanded=bbcb bccb",
    ),
    (
        "repair",
        "mindist",
        "repair mindist rules=18 rule=1 count=9 spans=57-205,502-650,794-943 expanded=bbcb bdbb",
    ),
    (
        "sequitur",
        "none",
        "sequitur none rules=201 rule=75 count=66 spans=14-115,16-117,96-197 expanded=bcbc bcbc",
    ),
    (
        "sequitur",
        "exact",
        "sequitur exact rules=63 rule=46 count=23 spans=75-181,132-234,223-329 expanded=bbcb bccb",
    ),
    (
        "sequitur",
        "mindist",
        "sequitur mindist rules=13 rule=4 count=4 spans=318-475,765-921,1052-1209 expanded=dabb cbbd bbcb",
    ),
]


@pytest.mark.parametrize("grammar, nr_strategy, expected", ECG_PINS)
def test_ecg0606_cross_port_pins(grammar, nr_strategy, expected):
    g = series_to_grammar(ECG, 100, 4, 4, nr_strategy, 0.01, grammar)
    # rules= counts the rules without R0: len(g) - 1.
    non_r0 = [r for rid, r in g.items() if rid != 0]
    top = min(non_r0, key=lambda r: (-len(r.spans), r.rule_id))
    spans = ",".join(f"{s}-{e}" for s, e in top.spans[:3])
    line = (
        f"{grammar} {nr_strategy} rules={len(non_r0)} rule={top.rule_id} "
        f"count={len(top.spans)} spans={spans} expanded={top.expanded_rule_string}"
    )
    assert line == expected
