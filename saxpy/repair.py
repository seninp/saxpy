"""RePair grammar inference.

A pure-Python port of the RePair (Recursive Pairing) algorithm from the sibling
jMotif C++/R project. RePair (Larsson & Moffat, 1999) is an off-line,
dictionary-based grammar compressor: it repeatedly finds the most frequent pair
of adjacent symbols (a *digram*) in the work string and replaces every
occurrence with a new rule symbol, until no digram occurs more than once. The
resulting grammar's rules are the recurring patterns of the input; positions
never covered by any rule are, conversely, the rare / anomalous ones -- the idea
exploited by :func:`saxpy.rra.find_discords_rra`.

The entry point is :func:`str_to_repair_grammar`.

Order rules: when several digrams share the maximal frequency, the one whose first
(leftmost) occurrence in the current work string comes first is substituted first.
A digram's occurrences are substituted left to right, as in Java GI ``NewRepair``;
in an odd run such as ``a a a`` the first pair is taken and the overlapping one
dropped, giving ``R1 a``. The grammar, rule numbering included, is therefore a
function of the input alone. Java GI 2.2.0 and jmotif-R 1.4.0
follow the same order rules. Their releases up to GI 2.1.1 and jmotif-R 1.3.3 break
frequency ties in hash iteration order, so on tied inputs
their rule numbering, and sometimes the rules themselves, can differ from this port.
"""

import heapq
import re
from dataclasses import dataclass, field


@dataclass
class GrammarRule:
    """A single grammar rule (or R0, the compressed top-level string).

    ``rule_id`` 0 is R0. ``rule_string`` is the rule's right-hand side: tokens and
    rule names (``R`` plus a rule id), space-joined. ``expanded_rule_string`` is the
    full terminal expansion of the rule (space-joined, no trailing space).
    ``occurrences`` are the left-symbol token positions where the rule applies, and
    ``intervals`` the corresponding ``(start, end)`` token spans (``end - start``
    equals the number of spaces in the expansion, i.e. one less than the token
    count). ``spans`` holds the corresponding ``(start, end)`` time-series spans
    (0-based, ``start`` inclusive, ``end`` exclusive) when the grammar is built by
    :func:`saxpy.rra.series_to_grammar`; it is empty for R0 and in grammars returned
    by :func:`str_to_repair_grammar` and :func:`saxpy.sequitur.str_to_sequitur_grammar`.
    """

    rule_id: int
    rule_string: str = ""
    expanded_rule_string: str = ""
    occurrences: list = field(default_factory=list)
    intervals: list = field(default_factory=list)
    spans: list = field(default_factory=list)


# The name of GrammarRule before Sequitur grammars shared the type.
RepairRule = GrammarRule


class _Symbol:
    """A terminal token in the work string."""

    __slots__ = ("payload", "str_index")

    def __init__(self, payload, str_index):
        self.payload = payload
        self.str_index = str_index

    def is_guard(self):
        return False

    def to_string(self):
        return self.payload


class _Guard(_Symbol):
    """A non-terminal standing in for a rule; reuses the left-symbol position."""

    __slots__ = ("rule",)

    def __init__(self, rule, str_index):
        # A guard occupies the left symbol's original position, so it stays
        # reachable as r0[str_index] for later digram bookkeeping.
        super().__init__(f"R{rule.rule_id}", str_index)
        self.rule = rule

    def is_guard(self):
        return True

    def get_expanded_string(self):
        return self.rule.expanded_rule_string


class _SymbolRecord:
    """A node of the R0 work string (a doubly-linked list)."""

    __slots__ = ("payload", "prev", "next")

    def __init__(self, payload):
        self.payload = payload
        self.prev = None
        self.next = None


class _Digram:
    __slots__ = ("digram", "freq")

    def __init__(self, digram, freq):
        self.digram = digram
        self.freq = freq


class _PriorityQueue:
    """Digrams ordered by frequency, highest first, then by first occurrence.

    ``first_position(digram)`` returns the digram's leftmost occurrence in the current
    work string. A heap holds ``(-freq, first_position, digram)`` entries; a frequency
    change pushes a new entry, and :meth:`dequeue` skips entries whose frequency is no
    longer the digram's. Two digrams cannot share a first position, so the order is
    total. Digrams dropping below frequency 2 are evicted: a digram occurring once
    cannot found a rule.

    An entry whose frequency still matches also has the current first position. A
    queued digram's occurrence list changes only by losing an occurrence, and every
    loss lowers its frequency through :meth:`update_digram_frequency`, which pushes a
    fresh entry. Positions are appended only to digrams that contain the rule being
    built; those are new, so they are queued after the round, with a fresh entry.
    """

    def __init__(self, first_position):
        self.first_position = first_position
        self.heap = []
        self.nodes = {}  # digram string -> _Digram, for every queued digram

    def _push(self, digram):
        heapq.heappush(self.heap, (-digram.freq, self.first_position(digram.digram), digram.digram))

    def enqueue(self, digram):
        if digram.digram in self.nodes:
            raise ValueError(f"digram already queued: {digram.digram}")
        self.nodes[digram.digram] = digram
        self._push(digram)
        return digram

    def dequeue(self):
        while self.heap:
            neg_freq, _, digram_string = heapq.heappop(self.heap)
            digram = self.nodes.get(digram_string)
            if digram is None or digram.freq != -neg_freq:
                continue  # stale entry
            del self.nodes[digram_string]
            return digram
        return None

    def update_digram_frequency(self, digram_string, new_value):
        digram = self.nodes.get(digram_string)
        if digram is None or new_value == digram.freq:
            return
        if new_value < 2:
            del self.nodes[digram_string]
            return
        digram.freq = new_value
        self._push(digram)


# jmotif-gi (GIUtils.checkTokens) rejects these tokens: its rule strings name rules "R" plus a
# number, and it stores a reference to rule r as the string 100000 + r.
_RESERVED = re.compile(r"[R$\\]|\A\+?0*[1-9][0-9]{5,}\Z")


def _check_tokens(s):
    """Split at single spaces, reporting a misplaced space before any reserved token."""
    if not s:
        return []
    position = None
    if s.startswith(" "):
        position = 0
    elif (pair := s.find("  ")) != -1:
        position = pair + 1
    elif s.endswith(" "):
        position = len(s) - 1
    if position is not None:
        raise ValueError(
            f"space at position {position} is misplaced: use one space between tokens "
            "and none at either end."
        )

    tokens = s.split(" ")
    for token in dict.fromkeys(tokens):
        if _RESERVED.search(token):
            raise ValueError(
                f"token {token!r} at position {tokens.index(token)} is reserved for rule "
                "names: a token must not contain R, $ or a backslash, or be an integer of "
                "100000 or more."
            )
    return tokens


def _count_spaces(s):
    """Count literal space characters (matches the C++ ``_count_spaces``)."""
    return s.count(" ")


def str_to_repair_grammar(s):
    """Infer a RePair grammar from a space-delimited string of tokens.

    Args:
        s: the input string, tokens separated by spaces. Use exactly one space between
            tokens. Tabs and newlines are part of a token. The empty string gives R0
            alone. To infer a grammar directly from a time series, use
            :func:`saxpy.rra.series_to_grammar` (:func:`saxpy.sax.sax_via_window` returns
            a ``word -> positions`` dict, not a string).

    Returns:
        A ``dict`` mapping ``rule_id -> GrammarRule``. Rule 0 is R0, the compressed top-level
        string; its ``expanded_rule_string`` is the tokens joined by single spaces, with a
        trailing space (as in the reference), and its interval is ``(0, number of tokens)``.
        The ``rule_string`` of any other rule is the digram it replaces. Each rule's
        ``spans`` is empty (``[]``).

    Raises:
        TypeError: ``s`` is not a string.
        ValueError: a leading, trailing or repeated space. The message gives its character
            position from 0, counting the second space of a pair as the offending one.
            Spaces are checked before reserved tokens.
        ValueError: a token contains ``R``, ``$`` or a backslash, or is an integer of 100000
            or more, as in jmotif-gi and :func:`saxpy.sequitur.str_to_sequitur_grammar` (such
            a token could clash with a rule name); the message names the token and its
            position, counted in tokens from 0.

    Examples:
        >>> g = str_to_repair_grammar("abc abc cba cba bac xxx abc abc cba cba bac")
        >>> g[0].rule_string
        'R4 xxx R4'
        >>> g[4].rule_string
        'R3 bac'
        >>> g[4].expanded_rule_string
        'abc abc cba cba bac'
    """
    if not isinstance(s, str):
        raise TypeError("RePair input must be a string of space-delimited tokens.")

    tokens = _check_tokens(s)

    if not tokens:
        # Empty input: a degenerate grammar with only R0.
        r0 = GrammarRule(rule_id=0, rule_string="", expanded_rule_string=" ")
        r0.occurrences.append(-1)
        r0.intervals.append((0, 0))
        return {0: r0}

    next_rule_id = 1

    # The R0 work string: a fixed-length list of records indexed by original
    # token position, with prev/next links. Records are mutated in place.
    r0 = []
    n = len(tokens)  # fixed original token count; boundary tests use this

    # Each digram's occurrences are a doubly linked list over token positions, so appending
    # one, removing one and reading the leftmost take constant time: digram_table maps a
    # digram to its list ``occs`` = [head, tail, count], and occ_prev and occ_next hold each
    # position's links.
    occ_prev = [-1] * n
    occ_next = [-1] * n
    digram_table = {}

    def _add_occ(digram, pos):
        occ_next[pos] = -1
        occs = digram_table.get(digram)
        if occs is None:
            occ_prev[pos] = -1
            digram_table[digram] = [pos, pos, 1]
        else:
            occ_prev[pos] = occs[1]
            occ_next[occs[1]] = pos
            occs[1] = pos
            occs[2] += 1

    def _remove_occ(digram, pos):
        """Unlink ``pos`` from the list of ``digram`` and return the digram's new count."""
        occs = digram_table[digram]
        p, q = occ_prev[pos], occ_next[pos]
        if p == -1:
            occs[0] = q
        else:
            occ_next[p] = q
        if q == -1:
            occs[1] = p
        else:
            occ_prev[q] = p
        occs[2] -= 1
        if occs[2] == 0:
            del digram_table[digram]
        return occs[2]

    old_token = None
    for i, token in enumerate(tokens):
        rec = _SymbolRecord(_Symbol(token, i))
        r0.append(rec)
        if i > 0:
            digram_str = old_token + " " + token
            _add_occ(digram_str, i - 1)
            r0[i - 1].next = rec
            rec.prev = r0[i - 1]
        old_token = token

    # Occurrence lists stay in ascending order: they start that way, positions are
    # appended in the left-to-right substitution order and only ever removed, so the
    # head is the leftmost occurrence.
    queue = _PriorityQueue(lambda digram: digram_table[digram][0])
    for digram_str, occs in digram_table.items():
        if occs[2] > 1:
            queue.enqueue(_Digram(digram_str, occs[2]))

    # Each grammar rule's metadata, keyed by rule id.
    rules = {}

    entry = queue.dequeue()
    while entry is not None:
        # Take this digram's occurrences left to right, as Java GI does. An occurrence that
        # overlaps the one before it (a a a) goes into ``removed`` and is skipped.
        digram = entry.digram
        occ_seq = []
        pos = digram_table.pop(digram)[0]
        while pos != -1:
            occ_seq.append(pos)
            pos = occ_next[pos]

        first_record = r0[occ_seq[0]]
        second_record = first_record.next

        rule_id = next_rule_id
        next_rule_id += 1
        rule_name = "R" + str(rule_id)

        # Expanded string is computed BEFORE the occurrence loop, while the
        # links at the leftmost occurrence are still pristine.
        first_sym = first_record.payload
        second_sym = second_record.payload
        left = first_sym.get_expanded_string() if first_sym.is_guard() else first_sym.to_string()
        right = (
            second_sym.get_expanded_string() if second_sym.is_guard() else second_sym.to_string()
        )
        expanded = left + " " + right

        rule = GrammarRule(rule_id=rule_id, rule_string=digram, expanded_rule_string=expanded)
        rules[rule_id] = rule

        # Insertion-ordered set: a plain Python ``set`` would iterate in an
        # order that varies across processes (string hash randomization),
        # making the grammar non-deterministic. A dict preserves insertion
        # order, so the same input always yields the same grammar.
        new_digrams = {}
        removed = set()

        for occ in occ_seq:
            if occ in removed:
                continue

            curr_sym = r0[occ]
            next_sym = curr_sym.next
            old_first = curr_sym.payload

            guard = _Guard(rule, occ)
            rule.occurrences.append(occ)

            # Place the guard, and relink around the consumed second symbol.
            curr_sym.payload = guard
            next_not_null = next_sym.next
            curr_sym.next = next_not_null
            if next_not_null is not None:
                next_not_null.prev = curr_sym

            prev_not_null = curr_sym.prev
            # (curr_sym.prev is already correct; mirror the C++ for clarity.)

            # Fix the OLD LEFT digram (prev | old_first) -> (prev | rule). It is never the
            # digram being replaced: that occurrence would have come first and taken old_first.
            if occ > 0 and prev_not_null is not None:
                prev_idx = prev_not_null.payload.str_index
                ole_left_digram = prev_not_null.payload.to_string() + " " + old_first.to_string()
                new_freq = _remove_occ(ole_left_digram, prev_idx)
                queue.update_digram_frequency(ole_left_digram, new_freq)

                new_left_digram = prev_not_null.payload.to_string() + " " + rule_name
                _add_occ(new_left_digram, prev_idx)
                new_digrams[new_left_digram] = None

            # Fix the OLD RIGHT digram (next_sym | next_not_null) -> (rule | next_not_null).
            if occ < n - 2 and next_not_null is not None:
                next_idx = next_sym.payload.str_index
                ole_right_digram = (
                    next_sym.payload.to_string() + " " + next_not_null.payload.to_string()
                )
                if ole_right_digram == digram:  # an overlapping occurrence: a a a
                    removed.add(next_idx)
                else:
                    new_freq = _remove_occ(ole_right_digram, next_idx)
                    queue.update_digram_frequency(ole_right_digram, new_freq)

                new_right_digram = rule_name + " " + next_not_null.payload.to_string()
                _add_occ(new_right_digram, curr_sym.payload.str_index)
                new_digrams[new_right_digram] = None

        # Enqueue the newly created digrams that occur more than once. Each contains the new
        # rule's name, and no token contains R (_check_tokens), so none is queued yet.
        for st in new_digrams:
            occs = digram_table.get(st)
            if occs is not None and occs[2] > 1:
                queue.enqueue(_Digram(st, occs[2]))

        entry = queue.dequeue()

    # Compose the final R0 by walking the linked list from the first record.
    parts = []
    ptr = r0[0]
    while ptr is not None:
        parts.append(ptr.payload.payload)
        ptr = ptr.next
    r0_string = " ".join(parts)

    # Assemble results.
    result = {}
    r0_rule = GrammarRule(rule_id=0, rule_string=r0_string, expanded_rule_string=s + " ")
    r0_rule.occurrences.append(-1)
    r0_rule.intervals.append((0, n))
    result[0] = r0_rule

    for rid, rule in rules.items():
        spaces = _count_spaces(rule.expanded_rule_string)
        rule.intervals = [(occ, occ + spaces) for occ in rule.occurrences]
        result[rid] = rule

    return result
