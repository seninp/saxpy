"""Sequitur grammar inference.

A port of jmotif-gi's Sequitur (Java package ``net.seninp.gi.sequitur``), which carries
this notice:

    This class is part of a Java port of Craig Nevill-Manning's Sequitur algorithm.
    Copyright (C) 1997 Eibe Frank

Eibe Frank released that port under the GNU General Public License, version 2 or later;
Manfred Lerner and Pavel Senin adapted it to SAX words for jMotif. The algorithm is
Nevill-Manning and Witten's (*Identifying hierarchical structure in sequences: a
linear-time algorithm*, JAIR 7, 1997).

Sequitur reads the tokens one at a time. When the last two symbols of R0 have occurred
before as a pair (a *digram*), the name of one rule replaces both occurrences; a rule that
is then named only once is put back in place of its name. The entry point is
:func:`str_to_sequitur_grammar`. It gives the grammar jmotif-gi 2.2.0 gives for the same
tokens: the same rules, rule numbers and occurrences.

As in jmotif-gi, a grammar can contain the same digram twice, or a rule named once.
jmotif-gi does not index the digram formed where a rule's body is put back in place of its
name. In a run ``x x x`` it indexes one of the two overlapping pairs, and when that pair is
replaced it does not index the other. For ``a b a a b a b a`` the grammar is
``R0 -> R1 R1 b a``, ``R1 -> a b a``, with ``b a`` in both rules. Every grammar expands to
its input.

Symbols are rows of parallel lists: ``sym`` (the value) and the links ``nxt`` and ``prv``.
With ``T`` distinct tokens, a token's value is its id, ``0 .. T - 1``; a reference to rule
``r`` is ``T + r``; the guard that closes rule ``r``'s list into a ring is ``-1 - r``. Here
``r`` counts rules in the order of their creation; the reported numbers are assigned at the
end. The digram index maps ``left << 32 | right`` to the row where the digram starts. Rows
are never reused. Nothing recurses, so neither a long chain of matches nor a deep rule
hierarchy can exhaust the interpreter's stack.
"""

import re

from saxpy.repair import GrammarRule

# jmotif-gi (GIUtils.checkTokens) rejects these tokens: its rule strings name rules "R" plus a
# number, and it stores a reference to rule r as the string 100000 + r.
_RESERVED = re.compile(r"[R$\\]|\A\+?0*[1-9][0-9]{5,}\Z")


def _infer(seq, n_terminals):
    """Infer the grammar of the token ids ``seq``; return ``(sym, nxt, guard)``.

    ``guard[r]`` is the guard row of rule ``r``, and ``nxt`` leads from it through the rule's
    body and back to it.

    jmotif-gi checks a digram whenever two symbols are linked, and its check, match and
    substitute call one another. Here that is one loop over the last digram of R0, because no
    other digram can match: a substitution at the end of R0 leaves R0's guard on its right,
    and the digrams around the first reference to a new rule contain a symbol that did not
    exist before.
    """
    n = len(seq)
    sym = [-1, *seq]  # row 0 is R0's guard, rows 1 .. n are the tokens
    nxt = [0] * (n + 1)
    prv = [0] * (n + 1)
    count = [0]  # references to each rule
    guard = [0]
    index = {}
    get = index.get
    matched = []  # the rules of this token's matches
    last = 0  # the last row of R0
    for row in range(1, n + 1):
        cur, last = last, row
        nxt[cur] = row
        prv[row] = cur
        while cur:  # row 0 is R0's guard, and no digram starts at a guard
            left, right = sym[cur], sym[last]
            key = left << 32 | right
            found = get(key)
            if found is None:
                index[key] = cur
                break
            second = nxt[found]
            if second == cur:  # x x x: the stored digram overlaps this one
                break
            before, after = prv[found], nxt[second]
            if sym[before] < 0 and sym[after] < 0:
                rule = -1 - sym[before]  # the stored digram is a whole rule: reuse it
            else:
                # A new rule with a copy of the digram, and a reference to it in place of the
                # stored digram. The copy takes over the references of the symbols it replaces.
                rule = len(count)
                name = n_terminals + rule
                g = len(sym)
                nt = g + 3
                sym += (-1 - rule, left, right, name)
                nxt += (g + 1, g + 2, g, after)
                prv += (g + 2, g, g + 1, before)
                nxt[before] = prv[after] = nt
                guard.append(g)
                count.append(1)
                index[key] = g + 1
                # a replaced symbol's digram leaves the index only if that symbol owns the entry
                x, y = sym[before], sym[after]
                if x >= 0:
                    old = x << 32 | left
                    if get(old) == before:
                        del index[old]
                    index[x << 32 | name] = before
                if y >= 0:
                    old = right << 32 | y
                    if get(old) == second:
                        del index[old]
                    index[name << 32 | y] = nt
            # a reference to the rule in place of the digram at the end of R0
            p = prv[cur]
            x = sym[p]
            if x >= 0:
                old = x << 32 | left
                if get(old) == p:
                    del index[old]
            if left >= n_terminals:
                count[left - n_terminals] -= 1
            if right >= n_terminals:
                count[right - n_terminals] -= 1
            count[rule] += 1
            nt = len(sym)
            sym.append(n_terminals + rule)
            nxt.append(0)
            prv.append(p)
            nxt[p] = nt
            cur, last = p, nt
            matched.append(rule)
        # Rule utility, the last match first: a rule whose first symbol is the only reference
        # to another rule takes that rule's body in its place. As in jmotif-gi, the digram
        # where the body meets the symbol after it is not indexed.
        while matched:
            g = guard[matched.pop()]
            first = nxt[g]
            inner = sym[first] - n_terminals
            if inner >= 0 and count[inner] == 1:
                h = guard[inner]
                head, tail, right = nxt[h], prv[h], nxt[first]
                nxt[g], prv[head] = head, g
                nxt[tail], prv[right] = right, tail
    return sym, nxt, guard


def str_to_sequitur_grammar(s):
    """Infer a Sequitur grammar from a space-delimited string of tokens.

    The grammar is the one jmotif-gi 2.2.0 infers, in the form
    :func:`saxpy.repair.str_to_repair_grammar` returns. It can contain the same digram twice, or
    a rule named once (see the module text).

    Args:
        s: the input string, tokens separated by single spaces (e.g. a SAX
            string from :func:`saxpy.sax.sax_via_window`). As in jmotif-gi, a token must not
            contain ``R``, ``$`` or a backslash, or be an integer of 100000 or more. A leading
            space, a trailing space or two adjacent spaces make an empty token, which
            jmotif-gi skips.

    Returns:
        A ``dict`` mapping ``rule_id -> GrammarRule``, in ascending id. Rule 0 is R0, reported
        as RePair's R0: its ``expanded_rule_string`` is the input with a trailing space, its
        occurrence ``-1`` and its interval ``(0, number of tokens)``. The other rules are
        numbered in the order in which R0, then R1, and so on, first name them, so a rule can
        name a rule with a higher number. ``rule_string`` is the rule's right-hand side, which
        can be longer than two symbols. ``occurrences`` are the token positions of every copy
        of the rule in the parse of the input, ascending; a rule named inside another rule
        has one for each copy of that rule.

    Raises:
        TypeError: ``s`` is not a string.
        ValueError: a token is one of those jmotif-gi rejects. The position in the message
            counts empty tokens.

    Examples:
        >>> g = str_to_sequitur_grammar("a b c d b c a b c d b c")
        >>> [rule.rule_string for rule in g.values()]
        ['R1 R1', 'a R2 d R2', 'b c']
        >>> g[1].expanded_rule_string, g[1].occurrences, g[1].intervals
        ('a b c d b c', [0, 6], [(0, 5), (6, 11)])
        >>> g[2].occurrences
        [1, 4, 7, 10]
    """
    if not isinstance(s, str):
        raise TypeError("Sequitur input must be a string of space-delimited tokens.")
    tokens = s.split(" ")
    ids = {}
    seq = [ids.setdefault(token, len(ids)) for token in tokens]
    names = list(ids)
    for token in names:
        if _RESERVED.search(token):
            raise ValueError(
                f"token {token!r} at position {tokens.index(token)} is reserved for rule "
                "names: a token must not contain R, $ or a backslash, or be an integer of "
                "100000 or more."
            )
    n_terminals = len(names)
    sym, nxt, guard = _infer(seq, n_terminals)

    # jmotif-gi's rule numbers: breadth first from R0, each rule numbered when first named.
    # A body holds token ids and, for a reference to the rule numbered q, -q.
    number = {0: 0}
    order = [0]  # the rules by number; grows while it is read
    bodies = []
    for r in order:
        body = []
        row = nxt[guard[r]]
        while sym[row] >= 0:
            v = sym[row]
            if v >= n_terminals:
                q = v - n_terminals
                if q not in number:
                    number[q] = len(order)
                    order.append(q)
                v = -number[q]
            body.append(v)
            row = nxt[row]
        bodies.append(body)

    # each rule's length in tokens and the rules it names with their offsets, named rules first
    size = [0] * len(bodies)
    named = [None] * len(bodies)
    stack = [0]
    while stack:
        r = stack[-1]
        if named[r] is not None:
            stack.pop()
            continue
        unsized = [-v for v in bodies[r] if v < 0 and named[-v] is None]
        if unsized:
            stack += unsized
            continue
        offset, named[r] = 0, []
        for v in bodies[r]:
            if v < 0:
                named[r].append((-v, offset))
                offset += size[-v]
            else:
                offset += 1
        size[r] = offset

    # occurrences: the parse tree in pre-order, rules only, so each list comes out ascending
    occurrences = [[] for _ in bodies]
    walk = [(0, 0)]
    while walk:
        r, start = walk.pop()
        occurrences[r].append(start)
        walk += [(q, start + offset) for q, offset in reversed(named[r])]

    rule_strings = [" ".join(f"R{-v}" if v < 0 else names[v] for v in body) for body in bodies]
    grammar = {0: GrammarRule(0, rule_strings[0], s + " ", [-1], [(0, len(tokens))])}
    for r in range(1, len(bodies)):
        starts, last = occurrences[r], size[r] - 1
        expansion = " ".join(tokens[starts[0] : starts[0] + size[r]])
        grammar[r] = GrammarRule(
            r, rule_strings[r], expansion, starts, [(o, o + last) for o in starts]
        )
    return grammar
