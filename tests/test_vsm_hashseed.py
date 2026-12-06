"""SAX-VSM cosine distances do not depend on the string-hash seed (SXP2-F01).

cosine_measure summed over a set of words, and str hashes are randomized per process, so
the sums were added in a different order in each process: the distance bits changed from
run to run, and two classes tied in exact arithmetic could come out equal, A ahead or B
ahead. The sums now run in sorted word order.
"""

import os
import subprocess
import sys
from pathlib import Path

import saxpy

SCRIPT = r"""
import hashlib
import numpy as np
from saxpy.saxvsm import cosine_distance, series_to_wordbag, train_tfidf

# two classes whose weight vectors are permutations of each other: tied in exact arithmetic
vals = [0.1, 0.7, 0.3, 1.9, 0.45]
words = ["abca", "bcad", "cdab", "dabc", "aadd"]
tfidf = {"classes": ["A", "B", "C"], "vectors": {"cccc": [0.0, 0.0, 2.0]}}
for i, w in enumerate(words):
    tfidf["vectors"][w] = [vals[i], vals[(i + 1) % 5], 0.0]
out = [repr(sorted((k, v.hex()) for k, v in cosine_distance(tfidf, dict.fromkeys(words, 1)).items()))]

rng = np.random.default_rng(3)
train = {
    "walk": [rng.standard_normal(128).cumsum() for _ in range(5)],
    "sine": [np.sin(np.arange(128) / 6) + rng.normal(0, 0.3, 128) for _ in range(5)],
}
t = train_tfidf(train, 30, 6, 6, "exact", 0.01)
for _ in range(10):
    bag = series_to_wordbag(rng.standard_normal(128).cumsum(), 30, 6, 6, "exact", 0.01)
    out.append(repr(sorted((k, v.hex()) for k, v in cosine_distance(t, bag).items())))
print(hashlib.sha256("\n".join(out).encode()).hexdigest())
"""


def test_distances_identical_across_hash_seeds():
    root = str(Path(saxpy.__file__).resolve().parent.parent)
    digests = set()
    for seed in range(6):
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
        run = subprocess.run(
            [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=True
        )
        digests.add(run.stdout.strip())
    assert len(digests) == 1
