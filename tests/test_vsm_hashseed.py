"""SAX-VSM cosine distances do not depend on the string-hash seed (SXP2-F01).

cosine_measure summed over a set of words, and str hashes are randomized per process, so
the sums were added in a different order in each process: the distance bits changed from
run to run, and two classes tied in exact arithmetic could come out equal, A ahead or B
ahead. The sums now run in sorted word order.

The tests below run the distances in fresh interpreters under different hash seeds, and
pin the bits of cosine_measure and cosine_distance in this process; run as a script, the
file prints those pins.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import saxpy
from saxpy.saxvsm import cosine_distance, cosine_measure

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


COSINES = [
    "0x1.6ca795c4165a0p-1",
    "0x1.8f4f54abd64d3p-1",
    "0x1.7f17fc07056f8p-1",
    "0x1.77c2969a15ef4p-1",
    "0x1.79545a300cb5cp-1",
    "0x1.9727d3291da28p-1",
    "0x1.848d0eeefd5f6p-1",
    "0x1.9a30d175b74b4p-1",
]


def _uniform(rng, n):
    """The values of rng.uniform(0.1, 9.0, n) where it rounds the product and the sum apart.
    On macOS arm64 NumPy 2.x fuses them in one multiply-add, and some draws differ in the last
    bit."""
    return (0.1 + (9.0 - 0.1) * rng.random(n)).tolist()


def cosines():
    """cosine_measure of eight pairs of 60-word vectors, as hex."""
    rng = np.random.default_rng(172)
    words = [f"w{i:02d}" for i in range(60)]
    out = []
    for _ in range(8):
        weights = dict(zip(words, _uniform(rng, 60), strict=True))
        bag = dict(zip(words, rng.integers(1, 40, 60).tolist(), strict=True))
        out.append(float(cosine_measure(weights, bag)).hex())
    return out


def test_cosine_measure_does_not_depend_on_the_hash_seed():
    """Its three sums run over the words in sorted order. In the order of a set, which changes
    with PYTHONHASHSEED, 60 terms round to other sums: checked under 40 seeds."""
    assert cosines() == COSINES


COSINE_DISTANCES = [
    ["0x1.2b13e656d7ad0p-2", "0x1.b56d57993d594p-3", "0x1.862cf9c1992c8p-3"],
    ["0x1.7f3745cb96258p-3", "0x1.79a82a5295e70p-3", "0x1.eb92df3b147c0p-3"],
    ["0x1.9648ce5e2d1e4p-3", "0x1.2846a0f7d27f6p-2", "0x1.1b4d166ac0510p-2"],
    ["0x1.090f8b5dc9240p-2", "0x1.125a9823aa2e8p-2", "0x1.1b0a2089c7eecp-2"],
]


def cosine_distances():
    """cosine_distance of four 60-word bags to three classes each, as hex, on the fast path."""
    rng = np.random.default_rng(294)
    words = [f"w{i:02d}" for i in range(60)]
    out = []
    for _ in range(4):
        vectors = {w: _uniform(rng, 3) for w in words}
        bag = dict(zip(words, rng.integers(1, 40, 60).tolist(), strict=True))
        distances = cosine_distance({"classes": ["a", "b", "c"], "vectors": vectors}, bag)
        out.append([float(d).hex() for d in distances.values()])
    return out


def test_cosine_distance_does_not_depend_on_the_hash_seed():
    """The fast path sums the bag and the class vectors in sorted word order (SXP2-F01); in
    the order of a set the sums differ: checked under 40 seeds.
    test_distances_identical_across_hash_seeds shows the same from outside, in six interpreters."""
    assert cosine_distances() == COSINE_DISTANCES


if __name__ == "__main__":
    print("COSINES =", repr(cosines()))
    print("COSINE_DISTANCES =", repr(cosine_distances()))
