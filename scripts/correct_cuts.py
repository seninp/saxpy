"""Correctly rounded normal quantiles Phi^-1(k/a), k=1..a-1, a=2..20, as %.17g.

The source of the literals in saxpy/alphabet.py (_CUTS); jmotif-sax 2.1.0 and jmotif-R 1.4.0
(to be released) hard-code the output of the same script. Not part of the package. Run it with
mpmath installed:

    uv run --with mpmath python scripts/correct_cuts.py

tests/test_cuts.py checks that saxpy's cuts print exactly this output (MD5
19e98396bf67818b65889bb5551bddfe).
"""

import mpmath

mpmath.mp.dps = 60
for a in range(2, 21):
    row = []
    for k in range(1, a):
        q = mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(k) / a - 1)
        row.append("%.17g" % float(q))  # float(mpf) rounds to nearest double  # noqa: UP031
    print(" ".join(row))
