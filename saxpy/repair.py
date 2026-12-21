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
from collections import defaultdict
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
    count).
    """

    rule_id: int
    rule_string: str = ""
    expanded_rule_string: str = ""
    occurrences: list = field(default_factory=list)
    intervals: list = field(default_factory=list)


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

    def contains_digram(self, digram_string):
        return digram_string in self.nodes

    def update_digram_frequency(self, digram_string, new_value):
        digram = self.nodes.get(digram_string)
        if digram is None:
            return None
        if new_value == digram.freq:
            return digram
        if new_value < 2:
            del self.nodes[digram_string]
            return None
        digram.freq = new_value
        self._push(digram)
        return digram


def _count_spaces(s):
    """Count literal space characters (matches the C++ ``_count_spaces``)."""
    return s.count(" ")


def _safe_remove(lst, value):
    """Remove the first occurrence of ``value`` from ``lst`` if present.

    Mirrors C++ ``erase(std::remove(...))``, which is a no-op when the value is
    absent.
    """
    try:
        lst.remove(value)
    except ValueError:
        pass


def str_to_repair_grammar(s):
    """Infer a RePair grammar from a space-delimited string of tokens.

    Args:
        s: the input string, tokens separated by single spaces (e.g. a SAX
            string from :func:`saxpy.sax.sax_via_window`).

    Returns:
        A ``dict`` mapping ``rule_id -> GrammarRule``. Rule 0 is R0, the
        compressed top-level string; its ``expanded_rule_string`` is the
        original input (with a trailing space, as in the reference). The
        ``rule_string`` of any other rule is the digram it replaces.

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

    # Append a trailing delimiter, as the reference does, then tokenize.
    s = s + " "
    str_length = _count_spaces(s)
    tokens = s.split(" ")
    # split() on the trailing space yields a final empty token; drop it.
    if tokens and tokens[-1] == "":
        tokens = tokens[:-1]

    if not tokens:
        # Empty input: a degenerate grammar with only R0.
        r0 = GrammarRule(rule_id=0, rule_string="", expanded_rule_string=s)
        r0.occurrences.append(-1)
        r0.intervals.append((0, str_length))
        return {0: r0}

    next_rule_id = 1

    # The R0 work string: a fixed-length list of records indexed by original
    # token position, with prev/next links. Records are mutated in place.
    r0 = []
    digram_table = defaultdict(list)  # digram string -> list of left positions

    old_token = None
    for i, token in enumerate(tokens):
        rec = _SymbolRecord(_Symbol(token, i))
        r0.append(rec)
        if i > 0:
            digram_str = old_token + " " + token
            digram_table[digram_str].append(i - 1)
            r0[i - 1].next = rec
            rec.prev = r0[i - 1]
        old_token = token

    n = len(r0)  # fixed original token count; boundary tests use this

    # Occurrence lists stay in ascending order: they start that way, positions are
    # appended in the left-to-right substitution order and only ever removed, so the
    # first entry is the leftmost occurrence.
    queue = _PriorityQueue(lambda digram: digram_table[digram][0])
    for digram_str, occ in digram_table.items():
        if len(occ) > 1:
            queue.enqueue(_Digram(digram_str, len(occ)))

    # Each grammar rule's metadata, keyed by rule id.
    rules = {}

    entry = queue.dequeue()
    while entry is not None:
        # Copy this digram's occurrence positions (the table changes during the loop),
        # reversed so that pop() takes them left to right, as Java GI does.
        occurrences = digram_table[entry.digram][::-1]

        first_record = r0[occurrences[-1]]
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

        rule = GrammarRule(rule_id=rule_id, rule_string=entry.digram, expanded_rule_string=expanded)
        rules[rule_id] = rule

        # Insertion-ordered set: a plain Python ``set`` would iterate in an
        # order that varies across processes (string hash randomization),
        # making the grammar non-deterministic. A dict preserves insertion
        # order, so the same input always yields the same grammar.
        new_digrams = {}

        while occurrences:
            occ = occurrences.pop()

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

            # Fix the OLD LEFT digram (prev | old_first) -> (prev | rule).
            if occ > 0 and prev_not_null is not None:
                ole_left_digram = prev_not_null.payload.to_string() + " " + old_first.to_string()
                table_entry = digram_table[ole_left_digram]
                _safe_remove(table_entry, prev_not_null.payload.str_index)
                new_freq = len(table_entry)
                if ole_left_digram == entry.digram:
                    _safe_remove(occurrences, prev_not_null.payload.str_index)
                queue.update_digram_frequency(ole_left_digram, new_freq)
                if new_freq == 0:
                    del digram_table[ole_left_digram]
                    new_digrams.pop(ole_left_digram, None)

                new_left_digram = prev_not_null.payload.to_string() + " " + rule_name
                digram_table[new_left_digram].append(prev_not_null.payload.str_index)
                new_digrams[new_left_digram] = None

            # Fix the OLD RIGHT digram (next_sym | next_not_null) -> (rule | next_not_null).
            if occ < n - 2 and next_not_null is not None:
                ole_right_digram = (
                    next_sym.payload.to_string() + " " + next_not_null.payload.to_string()
                )
                table_entry = digram_table[ole_right_digram]
                new_freq = len(table_entry) - 1
                _safe_remove(table_entry, next_sym.payload.str_index)
                if ole_right_digram == entry.digram:
                    _safe_remove(occurrences, next_sym.payload.str_index)
                queue.update_digram_frequency(ole_right_digram, new_freq)
                if new_freq == 0:
                    del digram_table[ole_right_digram]
                    new_digrams.pop(ole_right_digram, None)

                new_right_digram = rule_name + " " + next_not_null.payload.to_string()
                digram_table[new_right_digram].append(curr_sym.payload.str_index)
                new_digrams[new_right_digram] = None

        # Done with this digram.
        digram_table.pop(entry.digram, None)

        # Enqueue / refresh the newly created digrams that now occur > once.
        for st in new_digrams:
            if len(digram_table.get(st, ())) > 1:
                if queue.contains_digram(st):
                    queue.update_digram_frequency(st, len(digram_table[st]))
                else:
                    queue.enqueue(_Digram(st, len(digram_table[st])))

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
    r0_rule = GrammarRule(rule_id=0, rule_string=r0_string, expanded_rule_string=s)
    r0_rule.occurrences.append(-1)
    r0_rule.intervals.append((0, str_length))
    result[0] = r0_rule

    for rid, rule in rules.items():
        spaces = _count_spaces(rule.expanded_rule_string)
        rule.intervals = [(occ, occ + spaces) for occ in rule.occurrences]
        result[rid] = rule

    return result
