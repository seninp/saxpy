# saxpy — SAX and the algorithms built on it, in Python

[![build](https://github.com/seninp/saxpy/actions/workflows/build.yml/badge.svg)](https://github.com/seninp/saxpy/actions/workflows/build.yml)
[![PyPI](https://img.shields.io/pypi/v/saxpy.svg)](https://pypi.org/project/saxpy/)
[![coverage](https://codecov.io/github/seninp/saxpy/graph/badge.svg?branch=master)](https://codecov.io/github/seninp/saxpy?branch=master)
[![License](https://img.shields.io/github/license/seninp/saxpy)](https://github.com/seninp/saxpy/blob/master/LICENSE)

saxpy is the Python reference implementation of the jMotif SAX stack, released under
[GPL v2.0](https://github.com/seninp/saxpy/blob/master/LICENSE). It implements:

  * **[Symbolic Aggregate approXimation (SAX)](#10-simple-time-series-to-sax-conversion)**: discretizing a time series into a string, with [z-normalization](https://jmotif.github.io/sax-vsm_site/algorithm/znorm/) and [PAA](#20-sax-conversion-with-paa-aggregation-ie-chunking) [1]
  * **[HOT-SAX](#40-time-series-discord-discovery-with-hot-sax)**: exact time series discord (anomaly) discovery [3]
  * **[RePair](#50-grammar-inference-with-repair)**: grammar inference over the SAX representation [7]
  * **[RRA (Rare Rule Anomaly)](#60-time-series-discord-discovery-with-rra)**: grammar-based, variable-length discord discovery built on RePair [8]
  * **[SAX-VSM](#70-time-series-classification-with-sax-vsm)**: interpretable time series classification, with [discretization parameter optimization](#71-sax-vsm-discretization-parameters-optimization) [5]
  * **[SAX-ENERGY](#31-multi-dimensional-sax-sax-energy--sax-repeat--sax-independent)**, **[SAX-REPEAT](#31-multi-dimensional-sax-sax-energy--sax-repeat--sax-independent)**, **[SAX-INDEPENDENT](#31-multi-dimensional-sax-sax-energy--sax-repeat--sax-independent)**: SAX for multi-dimensional time series [4]

saxpy favours readable code and agreement with the R and Java implementations over speed. Use it
to read the algorithms, run experiments in Python, or reproduce results;
[jmotif-conformance](https://github.com/jMotif/jmotif-conformance) generates its golden
expectations from saxpy and checks R and Java against them. For large series or production
throughput, use the compiled R (`jmotif`) or Java (`jmotif-sax`, `jmotif-gi`, GrammarViz) packages.

**Also in:** Java ([SAX](https://github.com/jMotif/SAX)) · R ([jmotif](https://cran.r-project.org/package=jmotif)) — related: [GI](https://github.com/jMotif/GI), [SAX-VSM](https://github.com/jMotif/sax-vsm_classic), [GrammarViz](https://github.com/GrammarViz2/grammarviz2_src), [conformance tests](https://github.com/jMotif/jmotif-conformance)

## Install

saxpy requires **Python 3.10+**; pip pulls in its dependencies (`numpy`, `scipy`,
`scikit-learn`). To work on saxpy itself (tests, patches, the SAX-VSM examples that need the
bundled CBF files), clone the repository and follow [Development from source](#development-from-source).

The system Python on current macOS (Homebrew) and Debian/Ubuntu is
[externally managed](https://peps.python.org/pep-0668/), so a bare `pip install` fails there.
Install into a virtual environment:

    python3 -m venv ~/venvs/saxpy
    source ~/venvs/saxpy/bin/activate    # Windows: ~/venvs/saxpy\Scripts\activate
    python -m pip install -U pip
    pip install saxpy
    python -c "import saxpy; print(saxpy.__version__)"    # 2.4.0

With [uv](https://docs.astral.sh/uv/), create and activate the venv the same way (or with
`uv venv`), then run `uv pip install saxpy`; uv also refuses to install outside a virtual
environment.

The wheel includes the **ecg0606** ECG sample (`ecg0606_path()`). The UCR
**Cylinder-Bell-Funnel** files used in the SAX-VSM examples (§7) are only in the repository,
under `resources/data/cbf/`.

## Quick start

With the venv activated, run in Python:

    import numpy as np
    from saxpy import ecg0606_path, find_discords_hotsax, find_discords_rra

    ecg = np.genfromtxt(ecg0606_path(), delimiter=",")
    hotsax = find_discords_hotsax(
        ecg, win_size=100, num_discords=2, paa_size=4, alphabet_size=4
    )
    rra = find_discords_rra(
        ecg, win_size=100, paa_size=4, alphabet_size=4,
        num_discords=1, random_state=0,
    )
    print("ecg length:", len(ecg))          # 2299
    print("HOT-SAX top discord:", hotsax[0][0])  # 430 on ecg0606
    print("RRA spans:", len(rra))           # 1

The examples below (§1–§7) mostly import from submodules (`from saxpy.znorm import znorm`).
Both styles work.

### Import cheat sheet

Every function in the table is also re-exported from the top-level package
(`from saxpy import …`). **`saxpy.znorm`** and **`saxpy.paa`** are the functions, also after
a submodule import; the modules are `importlib.import_module("saxpy.znorm")` and
`importlib.import_module("saxpy.paa")`.

| Task | Import |
|------|--------|
| Sample ECG path | `from saxpy import ecg0606_path` |
| z-normalization | `from saxpy.znorm import znorm` |
| PAA | `from saxpy.paa import paa` |
| SAX string / sliding window | `from saxpy.sax import ts_to_string, sax_by_chunking, sax_via_window` |
| Alphabet breakpoints | `from saxpy.alphabet import cuts_for_asize` |
| HOT-SAX / brute-force discords | `from saxpy import find_discords_hotsax, find_discords_brute_force` |
| RePair grammar | `from saxpy.repair import str_to_repair_grammar` |
| RRA discords | `from saxpy import find_discords_rra` |
| SAX-VSM classify | `from saxpy.saxvsm import load_ucr_data, train_tfidf, classify_series, classification_accuracy` |
| SAX-VSM bags / TF·IDF | `from saxpy.saxvsm import series_to_wordbag, manyseries_to_wordbag, bags_to_tfidf, cosine_distance` |
| DIRECT parameter search | `from saxpy.saxvsm_optimize import optimize_parameters, cv_error` |

Attribute access (`import saxpy`, then `saxpy.find_discords_hotsax`) works for every row.

## Development from source

The project uses [uv](https://docs.astral.sh/uv/) for environments and packaging
(PEP 621 `pyproject.toml`, Hatchling build backend). From a clone:

    $ uv sync                 # create .venv and install saxpy + dev tools
    $ uv run pytest           # run the test suite (unit tests + doctests)
    $ uv run ruff check       # lint
    $ uv run ruff format      # format
    $ uv run mypy saxpy       # type-check

`uv run --python 3.10 pytest` (or 3.11, 3.12) runs the tests on another supported interpreter;
`uv build` writes a wheel and an sdist to `dist/`; `uv run pre-commit install` enables the
ruff and mypy hooks.

## SAX in a nutshell

SAX transforms a sequence of rational numbers (a time series) into a sequence of letters (a
string). Here a 128-point time series is converted into an 8-letter word:

![SAX in a nutshell](https://raw.githubusercontent.com/jMotif/SAX/master/src/resources/sax_transform.png)

More about SAX: [SAX overview by Jessica Lin](https://web.archive.org/web/2021/http://cs.gmu.edu/~jessica/sax.htm), [Eamonn Keogh's SAX page](https://www.cs.ucr.edu/~eamonn/SAX.htm), and the [SAX-VSM site's SAX page](https://jmotif.github.io/sax-vsm_site/algorithm/sax/).

### 1.0 Simple time series to SAX conversion

Converting a time series of any length to SAX starts with the alphabet cuts. `cuts_for_asize`
returns the cuts for a normal alphabet, here of size 3:

    from saxpy.alphabet import cuts_for_asize
    cuts_for_asize(3)

The leading `-inf` is the lower sentinel, so the array has `alphabet_size` entries:

    array([      -inf, -0.4307273,  0.4307273])

`ts_to_string` converts a z-normalized series to letters:

    import numpy as np
    from saxpy.alphabet import cuts_for_asize
    from saxpy.znorm import znorm
    from saxpy.sax import ts_to_string

    ts_to_string(znorm(np.array([-2, 0, 2, 0, -1])), cuts_for_asize(3))

which produces:

    'abcba'

### 2.0 SAX conversion with PAA aggregation (i.e., "chunking")

PAA (Piecewise Aggregate Approximation) is usually applied before SAX to reduce dimensionality
further. PAA splits the series into equal-sized segments and averages each one, so the example
above shrinks from five points to three letters:

    import numpy as np
    from saxpy.znorm import znorm
    from saxpy.paa import paa
    from saxpy.sax import ts_to_string
    from saxpy.alphabet import cuts_for_asize

    dat = np.array([-2, 0, 2, 0, -1])
    dat_paa_3 = paa(znorm(dat), 3)

    ts_to_string(dat_paa_3, cuts_for_asize(3))

which produces:

    'acb'

`sax_by_chunking(series, paa_size, alphabet_size=3, znorm_threshold=0.01)` z-normalizes,
PAA-reduces, and discretizes in one call:

    import numpy as np
    from saxpy.sax import sax_by_chunking

    sax_by_chunking(np.array([-2., 0, 2, 0, -1, 1, 3, 1, 0]), paa_size=3, alphabet_size=3)
    # 'bbc'

A window whose standard deviation is below `znorm_threshold` becomes zeros. The threshold must
be finite and > 0 here and in every function that takes one; 0, a negative value, NaN or `inf`
raises `ValueError`.

NaN values are filled in before any other work by `sax_by_chunking`, `sax_via_window`,
`find_discords_brute_force`, `find_discords_hotsax`, `find_discords_rra`, `series_to_wordbag`,
`manyseries_to_wordbag`, `train_tfidf`, `classify_series`, `classification_accuracy`, `cv_error`
and `optimize_parameters`: a run of NaN between two valid values becomes the straight line
between them, and leading and trailing NaN take the nearest valid value. The caller's array is
not changed; a series with no valid value raises `ValueError`. The series is converted to a
float array first: `None` counts as NaN, and a string raises `ValueError: series must be
numeric, got 'nan' at index 0`. The building blocks `znorm`,
`paa` and `ts_to_string` do not impute: they take the values as given. The same functions
reject `inf` and `-inf` before imputing, with `ValueError: series must be finite, got Inf at
index N` (or `-Inf`; N counts from 0, and a 2-D series gives `(row, column)`).
`saxpy.interpolate_nan(series)` applies both rules on its own:

    import numpy as np
    from saxpy import interpolate_nan

    interpolate_nan([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
    # array([1., 1., 2., 3., 4., 4.])

### 3.0 SAX conversion via a sliding window

To find anomalous (discord) and recurrent (motif) patterns, a time series is usually converted
to SAX with a sliding window. `sax_via_window` implements this:

    import numpy as np
    from saxpy.sax import sax_via_window

    dat = np.array([0., 0., 0., 0., 0., -0.270340178359072, -0.367828308500142,
                    0.666980581124872, 1.87088147328446, 2.14548907684624,
                    -0.480859313143032, -0.72911654245842, -0.490308602315934,
                    -0.66152028906509, -0.221049033806403, 0.367003418871239,
                    0.631073992586373, 0.0487728723414486, 0.762655178750436,
                    0.78574757843331, 0.338239686422963, 0.784206454089066,
                    -2.14265084073625, 2.11325193044223, 0.186018356196443,
                    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.519132472499234,
                    -2.604783141655, -0.244519550114012, -1.6570790528784,
                    3.34184602886343, 2.10361226260999, 1.9796808733979,
                    -0.822247322003058, 1.06850578033292, -0.678811824405992,
                    0.804225748913681, 0.57363964388698, 0.437113583759113,
                    0.437208643628268, 0.989892093383503, 1.76545983424176,
                    0.119483882364649, -0.222311941138971, -0.74669456611669,
                    -0.0663660879732063, 0., 0., 0., 0., 0.,])

    sax_via_window(dat, win_size=6, paa_size=3, alphabet_size=3, nr_strategy=None, znorm_threshold=0.01)

The result maps each SAX word to the start positions where it occurs, in order of first
occurrence (as IPython or Jupyter displays it):

    defaultdict(list,
                {'cca': [0, 1],
                 'bbc': [2],
                 'bac': [3, 19, 34, 45, 51],
                 'aac': [4, 10, 11, 30, 35],
                 'acb': [5, 16, 21, 37, 43],
                 'bca': [6, 17, 32, 38, 47, 48],
                 'cba': [7, 39, 49],
                 'caa': [8, 23, 24, 40],
                 'cab': [9, 50],
                 'abc': [12, 14, 36, 44],
                 'acc': [13, 52, 53, 54],
                 'bbb': [15, 18, 20, 22, 25, 26, 27, 28, 29, 41, 42, 46],
                 'bba': [31],
                 'cbb': [33]})

Most of the algorithms below build on `sax_via_window`. Its full signature:

    def sax_via_window(series, win_size, paa_size, alphabet_size=3,
                       nr_strategy='exact', znorm_threshold=0.01, sax_type='unidim')

`nr_strategy` is the numerosity reduction strategy, which collapses runs of identical or
near-identical consecutive words: `'exact'`, `'mindist'`, or `'none'` / `None` to keep every
window. `sax_type` selects the per-window strategy: `'unidim'` (the default, for 1-D series)
or one of the three multi-dimensional modes below, `'energy'`, `'repeat'` and
`'independent'`. Any other value raises `ValueError` listing the accepted ones; the test is
exact, so `'EXACT'` is an error.

### 3.1 Multi-dimensional SAX (SAX-ENERGY / SAX-REPEAT / SAX-INDEPENDENT)

For a multi-dimensional series (an `n x d` array of `n` timestamps over `d` dimensions),
`sax_type` selects how the dimensions are combined [4]:

  * `'independent'`: SAX-encode each dimension on its own and concatenate the per-dimension words;
  * `'energy'`: z-normalize across dimensions and aggregate the per-dimension energy;
  * `'repeat'`: run standard SAX per dimension, then k-means-cluster the multi-dimensional words into the requested alphabet.

For example, a 12-point, 2-dimensional series in the independent mode:

    import numpy as np
    from saxpy.sax import sax_via_window

    mts = np.column_stack([np.sin(np.linspace(0, 3, 12)),
                           np.cos(np.linspace(0, 3, 12))])

    sax_via_window(mts, win_size=6, paa_size=3, alphabet_size=3,
                   nr_strategy="none", znorm_threshold=0.01, sax_type="independent")
    # defaultdict(list, {'abccba': [0, 1], 'acccba': [2], 'acbcba': [3], 'ccacba': [4], 'cbacba': [5, 6]})

Each six-letter word is the 3-letter word of dimension 0 followed by that of dimension 1.

Further reading: the paper that introduces these variants, [Mohammad & Nishida, *Robust learning from demonstrations using multidimensional SAX*, ICCAS 2014](https://doi.org/10.1109/ICCAS.2014.6987960) [4] (pp. 64-71), and an open-access walkthrough of SAX-REPEAT for multivariate series in [Figueirêdo, Guarieiro & Nascimento, *Multivariate Real Time Series Data Using Six Unsupervised Machine Learning Algorithms*, IntechOpen 2020, §2.3](https://doi.org/10.5772/intechopen.94944).

### 4.0 Time series discord discovery with HOT-SAX

`find_discords_hotsax` implements the HOT-SAX discord discovery algorithm:

    import numpy as np
    from saxpy import find_discords_hotsax, ecg0606_path

    dd = np.genfromtxt(ecg0606_path(), delimiter=",")
    find_discords_hotsax(dd)

It returns the discords as `(position, nearest-neighbour distance)` pairs:

    [(430, 5.2790800061718395), (318, 4.175756357308694)]

The parameters are the sliding window size, the number of discords, the PAA and alphabet sizes,
the z-normalization threshold, the SAX type, and a seed:

    def find_discords_hotsax(series, win_size=100, num_discords=2, paa_size=3,
                             alphabet_size=3, znorm_threshold=0.01, sax_type='unidim',
                             random_state=None)

To verify discords or measure the HOT-SAX speed-up, saxpy also has a reference O(n²)
brute-force search, `find_discords_brute_force(series, win_size, num_discords=2, znorm_threshold=0.01, random_state=None)`:

    import numpy as np
    from saxpy import ecg0606_path
    from saxpy.discord import find_discords_brute_force

    dd = np.genfromtxt(ecg0606_path(), delimiter=",")
    find_discords_brute_force(dd[100:500], 100, 2)
    # [(73, 6.198555329625451), (219, 5.563692399101612)]

In HOT-SAX, `random_state` fixes the search order, and with it the number of distance calls;
the brute-force search accepts it but does not use it. The discords are the same for every
seed, because ties are broken on the lowest index. Both searches, and RRA (§6.0), stop when the
best remaining nearest-neighbour distance is below `saxpy.DISCORD_TOLERANCE` (1e-9): every
remaining window then has a repeat, exact or within rounding error. They can therefore return
fewer discords than asked for, or none, and log one INFO line through `logging` when they stop
there. jmotif-sax 2.1.0 (brute force and HOT-SAX) and jmotif-R 1.4.0 use the
same tolerance.

### 5.0 Grammar inference with RePair

`str_to_repair_grammar` infers a RePair grammar from a space-delimited string of SAX words (or
any tokens) and returns a dict mapping `rule_id` to a `RepairRule`. Rule 0 (R0) is the
compressed top-level string:

    from saxpy.repair import str_to_repair_grammar

    g = str_to_repair_grammar("abc abc cba cba bac xxx abc abc cba cba bac")
    g[0].rule_string           # 'R4 xxx R4'
    g[4].expanded_rule_string  # 'abc abc cba cba bac'

RePair is lossless: expanding R0 reproduces the input, and R0 has no repeated digram. The
algorithm repeatedly replaces the most frequent digram with a new rule, taking its occurrences
left to right: `a a a` becomes `R1 a`. When several digrams tie for the highest frequency,
saxpy replaces first the one that occurs first in the string. Java GI 2.1.1 also substitutes
left to right, and on inputs without ties its grammars equal saxpy's. Java GI 2.2.0 and jmotif-R
1.4.0 break ties the same way. GI 2.1.1 and jmotif-R 1.3.3 and earlier
break ties in hash-table order, so on tie-heavy inputs they can produce different rule ids and
rule counts from the same SAX string; with those releases, treat `rule_id` as local to one
implementation.

### 6.0 Time series discord discovery with RRA

The Rare Rule Anomaly (RRA) algorithm builds a RePair grammar over the SAX representation,
derives variable-length subsequences from the grammar rules, and searches them rarest-first.
`find_discords_rra` implements it:

    import numpy as np
    from saxpy import find_discords_rra, ecg0606_path

    dd = np.genfromtxt(ecg0606_path(), delimiter=",")
    find_discords_rra(dd, win_size=100, num_discords=2)

It returns a list of variable-length `RRADiscord` records with start and end positions and the
nearest-neighbour distance:

    [RRADiscord(rule_id=35, start=430, end=531, length=101, nn_distance=0.05258209490111305),
     RRADiscord(rule_id=8, start=315, end=418, length=103, nn_distance=0.041257250309891184)]

`nn_distance` is computed between z-normalized subsequences, so RRA, like HOT-SAX, compares
shapes. A candidate's neighbours are all the other rule intervals whose start lies outside its
exclusion zone, `[start - length, end)`, whatever their rule or length. A grammar-rule interval
is a candidate only if an interval of its own length starts outside that zone; otherwise its
nearest neighbour would be a shorter or longer interval resampled to its length. Uncovered
stretches (rule `-1`) are always candidates. On a periodic series this means the reported
discord, if any, is the closest same-length match that is out of phase: for
`sin(2 * pi * t / 50)` (600 points, w 50, PAA 4, alphabet 4, `"none"`) RRA reports [0, 51) at
0.0179, whose closest interval of length 51, [301, 352), is one sample out of phase. The rarest-first search
abandons a candidate only once it has a neighbour closer than the best discord so far, so the
reported discords and their `nn_distance` are exact for the candidate set and do not depend on
the search order or `random_state`. The signature:

    def find_discords_rra(series, win_size, paa_size=3, alphabet_size=3,
                          nr_strategy="none", znorm_threshold=0.01, num_discords=2,
                          random_state=0, span_cache_mb=256)

With `nr_strategy="exact"` or `"mindist"`, RRA since 2.3.0 can report a short stretch at the
start or end of the series as a discord: under numerosity reduction a rule occurrence ends at
the first window of its last word, and a word left outside every rule covers nothing, so such
stretches get no rule coverage. Use `"none"`, the default, with RRA; see the CHANGELOG's known
issue.

**Memory vs speed.** RRA compares the same grammar spans many times, so it caches each
z-normalized span for the whole search. `span_cache_mb` caps that cache (default 256 MiB). The
cap is a ceiling, not an allocation: the cache grows only to what the search needs, about
2.5–3 KiB per series point (12.8 MiB for stdb_308 at n = 5,400, 104 MiB for dutch_power at
n = 35,040). When the cap is reached, stored spans are still reused and new ones are computed
on every call. `0` disables the cache and `None` removes the cap. The results are identical
for every setting; only time and memory change.
[`benchmarks/span_budget.py`](https://github.com/seninp/saxpy/blob/master/benchmarks/span_budget.py) measures every row in one run and
checks that each budget finds the same discords:

<!-- span-budget:start -->
_Generated 2026-12-18 07:54 UTC by `uv run python benchmarks/span_budget.py --data-dir <GI test-data> --update-readme` (saxpy 2.4.0 (eda0f4e), Python 3.12.13, NumPy 2.5.5, AMD Ryzen 9 5950X 16-Core Processor; win=100, paa=4, alphabet=4, 2 discords, random_state=0, best of 3)._

| `span_cache_mb` | stdb_308 search | dutch_power search |
|---|---:|---:|
| 0 (off) | 8.8 s | 61.7 s |
| 8 | 2.9 s | 58.4 s |
| 16 | 1.7 s | 53.4 s |
| 64 | 1.7 s | 37.1 s |
| 256 (default) | 1.8 s | 15.4 s |
<!-- span-budget:end -->

The speedup appears once the budget covers about half of the search's working set, so the
default gives full speed up to roughly 85,000 points. For longer series, raise the cap if
the memory is available, or keep it as a bound.

### 7.0 Time series classification with SAX-VSM

SAX-VSM turns each training class into a single bag of SAX words, weights the words with
TF\*IDF, and assigns a new series to the class whose weight vector is closest in cosine angle [5].
saxpy provides the building blocks (`series_to_wordbag`, `manyseries_to_wordbag`,
`bags_to_tfidf`, `cosine_distance`, `class_for_bag`) and a convenience layer on top of them
(`load_ucr_data`, `train_tfidf`, `classify_series`, `classification_accuracy`).

On the Cylinder-Bell-Funnel dataset in the repository (run from the clone's root directory):

    from saxpy.saxvsm import load_ucr_data, train_tfidf, classification_accuracy

    # UCR/jMotif text format: class label in column 0, series values after.
    train = load_ucr_data("resources/data/cbf/CBF_TRAIN")  # {'1': [...], '2': [...], '3': [...]}
    test  = load_ucr_data("resources/data/cbf/CBF_TEST")

    # build the per-class TF*IDF vectors, then score the test split
    tfidf = train_tfidf(train, win_size=60, paa_size=8, alphabet_size=6,
                        nr_strategy="exact", znorm_threshold=0.01)
    classification_accuracy(test, tfidf, 60, 8, 6, "exact", 0.01)
    # 1.0  (all 900 test series classified correctly)

`bags_to_tfidf` and `train_tfidf` take an optional `tf_scheme`: `"log1p"` (the default,
`ln(1 + tf)`) or `"smart"` (`1 + ln(tf)`); [Cross-implementation alignment](#cross-implementation-alignment)
explains the default. `classify_series(series, tfidf, win_size, paa_size, ...)` classifies a
single series and returns the predicted label, or `None` when every class ties.

### 7.1 SAX-VSM discretization parameters optimization

The window, PAA, and alphabet sizes are the hidden parameters of SAX-VSM. saxpy selects them by
minimizing the leave-out cross-validation error on the training set with the DIRECT global
optimizer (`scipy.optimize.direct`), the same recipe as the Java DiRect sampler and the
jmotif-R README. On the same CBF training set as §7.0:

    import numpy as np
    from saxpy.saxvsm import load_ucr_data
    from saxpy.saxvsm_optimize import optimize_parameters

    train = load_ucr_data("resources/data/cbf/CBF_TRAIN")
    X = np.array([s for series in train.values() for s in series])
    y = np.array([lbl for lbl, series in train.items() for _ in series])

    optimize_parameters(X, y, max_iter=10, random_state=0)
    # {'window_size': 65, 'paa_size': 12, 'alphabet_size': 4,
    #  'cv_error': 0.0, 'evaluations': [...], 'nfev': 11}

`optimize_parameters` is deterministic: `random_state` (default `0`) fixes the k-fold
split, so every evaluation uses the same folds; leave-one-out CV (the default, `nfolds=None`)
does not shuffle. Pass `random_state=None` for new unseeded folds on each evaluation. The CV
objective is also
available as `cv_error(train_data, train_labels, params, ...)` for scoring a single parameter
point. Run independently, saxpy, jmotif-R, and Java each pick their own optimum and reach the
same test accuracy on the datasets we checked (CBF, Coffee, Gun_Point, Beef).

### 8.0 Time series motif discovery with EMMA

saxpy does not implement EMMA, the motif (recurrent pattern) counterpart to HOT-SAX, and no
port is planned. Use the [Java SAX library](https://github.com/jMotif/SAX) for EMMA.

## Cross-implementation alignment

The lowest-level steps (z-normalization, PAA segment means, Gaussian breakpoints, symbol
assignment) follow the same rules in saxpy 2.2.0 and later, jmotif-sax 2.1.0 (Java) and jmotif-R 1.4.0:

  * z-normalization uses the **population** standard deviation (divide by `n`), the Matrix Profile / MASS convention; saxpy and Java compute it with the corrected two-pass formula `(sum(d²) - sum(d)² / n) / n`;
  * univariate z-normalization and PAA use left-to-right **sequential summation**, as jmotif-R (`_paa2`, `_znorm`) and Java (`TSProcessor.paa`, `TSProcessor.znorm`) do, rather than NumPy pairwise reductions, so a PAA segment mean near zero gets the same symbol in every implementation;
    * discord distances are summed the same way: brute force, HOT-SAX and RRA add the squared differences left to right and take the square root last, as jmotif-sax (`EuclideanDistance`, `HOTSAXImplementation`) and GrammarViz 3.0.7 RRA do, so brute-force and HOT-SAX distances have the bits of jmotif-sax 2.1.0; saxpy sums a multi-dimensional window time point by time point, dimensions in order (jmotif-sax has no multi-dimensional discord search);
  * NaN values are filled in by linear interpolation before any other work, with the same arithmetic (`x[i0] + (x[i1] - x[i0]) * (k - i0) / (i1 - i0)`, in that order), so the imputed values are bit-equal, and `inf` or `-inf` in a series is rejected first with the same message; jmotif-sax 2.0.3 and jmotif-R 1.3.3 treat NaN and infinities otherwise;
  * PAA uses **fractional** segment boundaries (a sample straddling a segment edge is split by overlap);
  * a value exactly on a breakpoint maps to the symbol **above** the cut;
  * distance-based discord search compares **z-normalized** subsequences; HOT-SAX and brute force break distance ties on the lowest index, and no search reports a discord whose nearest-neighbour distance is below 1e-9.

On a window whose standard deviation is below `znorm_threshold`, or is NaN, the three give
zeros, so it gets the middle letter (for an even alphabet, the letter above 0). The breakpoints
are the same 190 doubles, bit for bit: jmotif-sax 2.1.0 and jmotif-R 1.4.0 hard-code the
literals saxpy has.

The released jmotif-sax 2.0.3 and jmotif-R 1.3.3 do not follow all of these rules. Besides NaN
and infinities, the differences include:

  * neither has the 1e-9 tolerance: on 600 points of `sin(2πt/50)` with w = 50, their brute force and HOT-SAX report three discords at about 3e-14, where saxpy reports none;
  * jmotif-sax 2.0.3 computes the standard deviation in one pass, so a window far from 0 can get other letters: `1e8 + [0, 0.01, 0.02, 0.03]` gives `bbcc` there and `abcd` in saxpy (PAA 4, alphabet 4);
  * both have 7-digit cuts for alphabets 3 and 4 (`±0.4307273`, `±0.6744898`), so a PAA value between one of their cuts and saxpy's gets another letter;
  * jmotif-R 1.3.3 keeps a flat window's raw values, and jmotif-sax 2.0.3 gives a window with a NaN standard deviation the first letter.

Higher layers can differ in detail. RePair may assign different rule ids or counts when
digram frequencies tie (§5.0). jmotif-R 1.3.3 substitutes RePair occurrences right to left,
which can shift a variable-length RRA span by one index relative to saxpy and Java while
overlapping the same HOT-SAX region, so the conformance tests check overlap rather than exact
span boundaries. jmotif-R 1.4.0 substitutes left to right (jmotif-R#54).
jmotif-R 1.3.3 and GrammarViz 3.0.x RRA skip every interval that starts where an already
compared interval starts, as saxpy 2.1.0 did, so their RRA discords can differ from saxpy's
(§6.0). jmotif-R 1.4.0 adopts the exclusion-zone rule and the same-length
candidate rule; GrammarViz plans both for a later release.

SAX-VSM uses the same TF\*IDF weight in saxpy, jmotif-R (1.3.3 and 1.4.0) and Java
`sax-vsm_classic` 2.1.2:
**log1p term frequency, `ln(1 + tf)`, with a natural-log IDF, `ln(N / df)`**. In a
cross-implementation study on CBF, Gun_Point, Coffee, Beef, OSULeaf, and Adiac, `log1p` tied or
beat the SMART scheme (`1 + ln(tf)`, `log10` IDF, which `sax-vsm_classic` used before) at the
tuned parameters on every dataset. The IDF base is a per-word constant factor that cancels in
the cosine, so it changes the printed weights but never a classification. On
Cylinder-Bell-Funnel all three implementations classify 900/900 test series correctly at
window 60, PAA 8, alphabet 6, with EXACT numerosity reduction.

[jmotif-conformance](https://github.com/jMotif/jmotif-conformance) holds the shared test cases
and the details.

## Comparison with other Python libraries

sktime, tslearn, pyts and aeon also convert time series to SAX words. Called as the line under
the table says, the four gave saxpy's word for every one of the table's random series whose length is a multiple
of the word size. They differ from saxpy, and from one another, in the cases below, so a check
of saxpy against one of them can show other words for the same series. Each case holds for the
versions named above the table.

<!-- compare-libs:start -->
_Generated 2026-12-18 07:58 UTC by `uv run --no-project --with . --with tslearn --with pyts --with aeon --with sktime --with stumpy --with mpmath python benchmarks/compare_sax_libs.py --update-readme` (saxpy 2.4.0 (eda0f4e), sktime 1.3.0, tslearn 0.11.0, pyts 0.14.2, aeon 1.7.0, stumpy 1.14.1, scipy 1.18.1, Python 3.12.13, NumPy 2.5.5, AMD Ryzen 9 5950X 16-Core Processor)._

| | saxpy | sktime | tslearn | pyts | aeon |
|---|---|---|---|---|---|
| Breakpoints that differ from the correctly rounded quantile (of 190) | 0 | 116, by up to 7 ulp | 116, by up to 7 ulp | 122, by up to 16 ulp | 116, by up to 7 ulp |
| A value exactly on a breakpoint gets the letter | above | above | above | below | above |
| Word of a flat series (alphabet 4) | `cccc` | `dddd` (its z-normalization is NaN) | `cccc` | `bbbb` | `cccc` |
| z-normalizing a near-flat series (SD 0.002) gives | zeros | unit variance | unit variance | unit variance | unit variance |
| PAA of 0, 1, …, 9 in 3 segments | [1.2, 4.5, 7.8] | [1.2, 4.5, 7.8] | [1, 4, 7.5] | [1.5, 4.5, 7.5] | [1.5, 5, 8] |
| Words equal to saxpy's, length a multiple of the word size (of 8,000) |  | 8,000 | 8,000 | 8,000 with `strategy="normal"`, 323 by default | 8,000 |
| Words equal to saxpy's, other lengths (of 6,000) |  | 6,000 | 3,818 | 3,835 | 2,400 |
| Sliding window | yes | only in `SAXlegacy` | no | yes | yes |
| Numeric MINDIST | no | no | yes | no | yes |
| Inverse transform | no | no | yes | no | yes |
| SAX-VSM | yes | no | no | yes | no |
| HOT-SAX and RRA discords | yes | no | no | no | no (it has the discord detectors MERLIN, MADRID, DAMP, STOMP and LeftSTAMPi) |
| Time for 2,000 series of 128 points | 51–55 ms | 1435–1438 ms | 945–1126 ms | 2–3 ms | 4 ms |

The word rows call sktime `SAX`; tslearn `SymbolicAggregateApproximation` after `TimeSeriesScalerMeanVariance`; pyts `SymbolicAggregateApproximation(strategy="normal")` after `StandardScaler` and `PiecewiseAggregateApproximation`; aeon `SAX(znormalized=False)`. saxpy's brute-force and HOT-SAX discords on ecg0606 (window 100, three discords) are the three windows with the largest nearest-neighbour distance in stumpy's distance profiles under saxpy's exclusion zone (one window; stumpy's default is a quarter of one): the same positions, and distances equal to within 1e-6. Of the 2,200 sliding-window words of ecg0606 (window 100, PAA 4, alphabet 4), 1 differs in pyts (window 1707) and 1 differs in aeon (window 87).
<!-- compare-libs:end -->

  * **PAA when the word size does not divide the length.** saxpy and sktime's `SAX` split a point that straddles two segments between them, as jmotif-sax and jmotif-R do. tslearn 0.11.0's `PiecewiseAggregateApproximation` uses whole segments whose lengths differ by at most one: segment `i` of `w` runs from point `i * n // w` up to `(i + 1) * n // w`. tslearn 0.10.0 gave each segment `n // w` points and dropped the points after the last whole segment. aeon's `PAA` uses whole segments of unequal length, the longer ones first (`np.array_split`). pyts's `PiecewiseAggregateApproximation` by default (`overlapping=True`) uses segments of equal length, some of which share a point with the next, and whole segments of unequal length with `overlapping=False`.
  * **pyts's `SymbolicAggregateApproximation` by default** takes its breakpoints from each series' own quantiles (`strategy="quantile"`); `strategy="normal"`, the default of its `BagOfWords` and `SAXVSM`, gives the Gaussian breakpoints of SAX. pyts gives a value that lies on a breakpoint the letter below it, as sktime's `SAXlegacy` does; the SAX paper, saxpy, sktime's `SAX`, tslearn and aeon give the letter above.
  * **Flat and near-flat series.** saxpy returns zeros for a standard deviation below `znorm_threshold` (0.01), so the series gets the middle letter (for an even alphabet, the letter above 0). sktime, tslearn, aeon and pyts's `StandardScaler` scale a near-flat series to unit variance, so its noise decides the letters. pyts's `BagOfWords` and `SAXVSM`, with their default `strategy="normal"`, leave a window unscaled below their `threshold_std` (0.01, measured after the whole series is standardized).
  * **z-normalization arithmetic.** saxpy adds left to right, as jmotif-sax and jmotif-R do, and takes the variance of the deviations `d` as `(sum(d**2) - sum(d)**2 / n) / n`, as jmotif-sax 2.1.0 does; NumPy's `mean` and `std`, which aeon's `SAX` calls, add in pairs. pyts's `BagOfWords` (with its default `strategy="normal"`) standardizes the whole series, then each window. A segment mean within rounding error of a breakpoint can then get another letter. Both sliding-window words counted under the table differ in this step: with saxpy's z-normalized window, left-to-right and pairwise PAA sums both give saxpy's word.
  * **Breakpoints.** sktime's `SAX`, tslearn and aeon compute them as `norm.ppf(k / a)` in double precision, pyts as `norm.ppf(np.linspace(0, 1, a + 1)[1:-1])`. The probability is rounded to a double before the quantile is taken, and `norm.ppf` adds its own rounding, so many differ from the correctly rounded quantile in the last digits. A correctly rounded quantile of the rounded probability would already miss 101 of the 190 for `k / a` and 109 for pyts's `linspace` values, on any platform. What `norm.ppf` adds depends on the platform, so the count in the table does too: with the same scipy, x86-64 Linux gives more than arm64 macOS. sktime's `SAXlegacy` uses breakpoints rounded to two decimals. The words of the whole-segment row agree all the same.

[`benchmarks/compare_sax_libs.py`](https://github.com/seninp/saxpy/blob/master/benchmarks/compare_sax_libs.py)
measures the numeric cells and looks most feature rows up in the installed libraries. Written
in the script, from a reading of the libraries' source, are the saxpy column, the discord row
and the SAX-VSM cells of tslearn and aeon. The libraries are not dependencies of saxpy; the script's docstring gives the command that runs it
in a throwaway environment.

## Discord discovery on the UCR anomaly archive

The UCR Time Series Anomaly Archive (`UCR_TimeSeriesAnomalyDatasets2021.zip` from
<https://www.cs.ucr.edu/~eamonn/time_series_data_2018/>) holds 250 univariate series. Each has
one labelled anomaly, after a training prefix whose end the file name gives. Each method gives
one answer for a series, a point in the test region (the points after the prefix). The answer
is right by Wu and Keogh's rule for the archive: with L = end − begin + 1, an answer P is right
if min(begin − L, begin − 100) < P < max(end + L, end + 100).

The windows, lengths, method settings, answer rules and the scoring rule were fixed before any
method saw the labels. Three rules were set after earlier runs had been scored against the
labels: the 600 s time limit (300 s in a first, partial run), the solo rerun of calls that did
not finish under load, and the rerun of MERLIN and MADRID calls on a second machine, at a limit
scaled by the two machines' times for one MERLIN call. The test-region bins of the second table
were chosen after the results were seen.

  * **Window.** "period" comes from the training prefix alone: the lag of the highest autocorrelation peak after the autocorrelation first goes below 0, within lags 10 to 1,000 (at most a third of the prefix), over its first 20,000 points; 100 when there is no such peak. Rule "100" uses window 100 on every series.
  * **RRA** (saxpy's `find_discords_rra`): PAA 4, alphabet 4; numerosity reduction `"none"` and `"exact"` at the period window, `"none"` at window 100, run on the test region; the answer is the centre of its top discord.
  * **HOT-SAX** (saxpy's `find_discords_hotsax`): PAA 3, alphabet 3, at both windows, run on the test region; the answer is the centre of its top discord. A call whose table of z-normalized windows would exceed 1 GiB is skipped and counts as wrong.
  * **One-line detectors** on the test region, as a baseline: the largest absolute difference, the largest moving standard deviation of the differences, and the smallest moving standard deviation of the series, the last two over 20 points.
  * **MERLIN** (aeon's `MERLIN`): its DRAG search, `MERLIN._find_index`, on the test region at up to 16 lengths evenly spaced from half the period window (at least 8 points) to twice it (at most half the test region), with the radius schedule of `MERLIN._predict`. `_predict` itself searches every integer length in that range and marks the start of each length's discord, without a single answer; here the answer is the centre of the discord with the largest distance divided by the square root of its length.
  * **MADRID** (aeon's `MADRID`): `predict_discords` on the whole series, the training prefix as its warm-up, at lengths from the same lower end in steps of a fifteenth of the range (capped at the shorter of prefix and test region); the answer is the centre of its `best_interval`.
  * **Time limit.** A call over its time limit counts as wrong. A call that does not finish while other runs share the machine is run again, on the same machine at the same limit or on a second machine at a scaled limit, and the rerun's result replaces the first. The note under the table names the machines and limits. The second machine was a virtual machine on an Intel Xeon Platinum 8488C (its environment records 192 CPUs), running one call at a time.

Each method ran in one configuration fixed in advance, so the table compares these
implementations as run, not the algorithms in general. MERLIN and MADRID are aeon's
implementations at the aeon version in the stamp. Where an answer is right, the IoU column
compares the method's interval with the labelled anomaly (intersection over union), and the
next column compares their lengths; a one-line detector gives a single point. The last column
counts right answers on the series where no one-line detector is right. "Not finished" counts
the calls still over the limit after any rerun. The second table counts right answers by the
length of the test region; its last column is part of the one before it.

<!-- ucr-anomaly:start -->
_Generated 2026-12-17 14:06 UTC by `uv run python benchmarks/ucr_anomaly.py report --published --update-readme`. RRA, HOT-SAX and the one-liners ran on 2026-12-15, AMD Ryzen 9 5950X 16-Core Processor, with saxpy 2.2.0 (5040373), Python 3.12.13, NumPy 2.5.5; MERLIN and MADRID ran on 2026-12-15, AMD Ryzen 9 5950X 16-Core Processor, with aeon 1.6.0 and saxpy 2.2.0 (5040373), Python 3.12.13, NumPy 2.3.5. No call is pending a solo rerun._

| Method | Right, of 250 | Not finished | IoU where right, median | Length ÷ anomaly length, median | Right on the 135 series no one-liner gets right |
|---|---:|---:|---:|---:|---:|
| RRA none, period | 128 (51%) | 9 | 0.40 | 1.02 | 59 (44%) |
| RRA exact, period | 52 (21%) | 0 | 0.46 | 0.92 | 16 (12%) |
| RRA none, 100 | 108 (43%) | 9 | 0.34 | 0.98 | 54 (40%) |
| HOT-SAX, period | 136 (54%) | 4 | 0.40 | 1.01 | 66 (49%) |
| HOT-SAX, 100 | 127 (51%) | 0 | 0.32 | 0.99 | 62 (46%) |
| `argmax(abs(diff(x)))` | 80 (32%) | 0 | – | – | – |
| `argmax(movstd(diff(x), 20))` | 85 (34%) | 0 | – | – | – |
| `argmin(movstd(x, 20))` | 30 (12%) | 0 | – | – | – |
| MERLIN | 103 (41%) | 79 | 0.40 | 1.27 | 48 (36%) |
| MADRID | 116 (46%) | 2 | 0.44 | 1.15 | 51 (38%) |

| Method | Test region < 40,000 points (163) | ≥ 40,000 (87) | Of these, ≥ 80,000 (48) |
|---|---:|---:|---:|
| RRA none, period | 106 (65%) | 22 (25%) | 9 (19%) |
| RRA exact, period | 46 (28%) | 6 (7%) | 1 (2%) |
| RRA none, 100 | 88 (54%) | 20 (23%) | 6 (12%) |
| HOT-SAX, period | 114 (70%) | 22 (25%) | 9 (19%) |
| HOT-SAX, 100 | 105 (64%) | 22 (25%) | 7 (15%) |
| `argmax(abs(diff(x)))` | 60 (37%) | 20 (23%) | 13 (27%) |
| `argmax(movstd(diff(x), 20))` | 63 (39%) | 22 (25%) | 16 (33%) |
| `argmin(movstd(x, 20))` | 25 (15%) | 5 (6%) | 0 (0%) |
| MERLIN | 92 (56%) | 11 (13%) | 0 (0%) |
| MADRID | 96 (59%) | 20 (23%) | 7 (15%) |

- A one-line detector is right on 115 of the 250 series.
- HOT-SAX, period: skipped 8 series, where its table of z-normalized windows would exceed 1 GiB; these count as wrong.
- Time limit: 600 s a call on the main run's machine, the AMD Ryzen 9 5950X 16-Core Processor, with 12 processes at once.
- Rerun alone on the main run's machine at 600 s: 32 calls that did not finish (RRA none, period: 12; RRA none, 100: 9; HOT-SAX, period: 5; MERLIN: 6); 8 finished, 4 right.
- Rerun alone on a second machine, the Intel(R) Xeon(R) Platinum 8488C (aeon 1.6.0, saxpy 2.3.0, Python 3.12.13, NumPy 2.3.5), at 1057 s: 106 calls that did not finish (MERLIN: 102; MADRID: 4); 27 finished, 19 right. The limit came from an earlier timing, recorded as “600 s x 277.8 / 157.7 (MERLIN 44, cloud vs 5950X)”; that timing is not in the input files.
- 55:MERLIN and 58:MERLIN did not finish when rerun alone on the main run's machine at 600 s and were not rerun on the second machine, where the other MERLIN reruns had 1057 s; they count as not finished.
- Check reruns, not counted: 44:MERLIN, 75:MERLIN and 183:MERLIN on the second machine gave the same answers as their counted reruns on the main run's machine, and took 1.61, 1.17 and 1.25 times as long (266.4 s vs 165.7 s, 665.7 s vs 570.0 s, 435.5 s vs 347.1 s). By these ratios the 1057 s limit on the second machine corresponds to 658 to 905 s on the main run's machine. 6 of the 19 right answers of the reruns on the second machine took longer than 701 s (600 s at the smallest ratio) and may not have finished in 600 s on the main run's machine: 1:MERLIN, 70:MERLIN, 170:MERLIN, 171:MERLIN, 182:MERLIN, 196:MERLIN.
<!-- ucr-anomaly:end -->

[`benchmarks/ucr_anomaly.py`](https://github.com/seninp/saxpy/blob/master/benchmarks/ucr_anomaly.py)
runs the methods, reruns single calls and generates the block. Neither the archive nor aeon is
a dependency of saxpy; the script's docstring gives the archive's checksum and the commands,
with aeon in a throwaway environment. The block's input files (the main run's results, the
reruns and their environments) are in
[`benchmarks/results/ucr-anomaly/`](https://github.com/seninp/saxpy/tree/master/benchmarks/results/ucr-anomaly),
and `tests/test_ucr_anomaly_report.py` regenerates the block from them.

## Algorithm performance

These numbers describe saxpy as a reference Python implementation. Use them to judge scale;
when raw speed matters, use the R or Java implementations.

Each row is a **real, non-periodic signal** of that length (tiling or exact repetition makes
discord search pathological, so it is avoided), discretized with `win=100, paa=4, alphabet=4`,
finding two discords with `random_state=0`. Each length is a different signal, so read the
rows as real-world cost at that scale, not as a controlled scaling curve. Measured on an AMD
Ryzen 9 5950X (one core, Python 3.13, NumPy 2.5) with a standalone benchmark harness. The
HOT-SAX timings include the blocked random-phase scan and the RRA timings the span cache, both
new in 2.1.0 (see [CHANGELOG.md](https://github.com/seninp/saxpy/blob/master/CHANGELOG.md)).
The tables were measured on 2026-12-17 on the changes released as 2.4.0: one benchmark
process at a time (each discord timing in a process of its own), pinned to one core with
single-threaded BLAS, and each run started at a 1-minute load average below 2 (it was 1.0–1.6).

### Count distance calls, not seconds

A discord search is a nearest-neighbour search, and its work is the number of
subsequence-to-subsequence distances it computes. That count is fixed by the algorithm and the
data: it is deterministic for a fixed `random_state`, the same on any CPU, and close to what
the R/C++ and Java implementations compute on the same data. Wall-clock time is not, because in
Python the cost of one distance depends far more on how it is computed than on the algorithm:

| how one distance is computed | search time per distance |
|---|---:|
| brute force: a whole row of distances in one vectorized NumPy call | ~0.04–0.1 µs |
| HOT-SAX: same-word neighbours one Python-level call each, the rest in growing blocks of one NumPy call | ~0.7–2 µs |
| RRA: variable-length spans, each z-normalized and PAA-reduced once, then cached; same-rule neighbours one Python-level call each, the rest in growing blocks of one NumPy call | ~3–5 µs |

That spread of up to about 100× per distance is larger than the differences between the
algorithms at these sizes, so wall-clock time ranks implementation styles rather than
algorithms. At n = 21,600, for example, RRA computes 0.12% of brute force's distances but takes
about 10% of its search time (5.2 s vs 42.7 s). The per-distance figures, the 100× and the 10%
are rounded to one significant digit.
Compare algorithms by distance calls; use wall-clock time to estimate how long a job takes in
saxpy.

**Distance calls** (share of brute force in parentheses):

| n | dataset | brute-force | HOT-SAX | RRA |
|------:|------------|------------:|--------:|----:|
| 2,299 | ecg0606 | 9,242,200 | 50,328 (0.54%) | 37,379 (0.40%) |
| 5,400 | stdb_308 | 55,146,303 | 926,574 (1.7%) | 549,034 (1.0%) |
| 21,600 | mitdbx_108 | 920,307,303 | 1,206,856 (0.13%) | 1,078,406 (0.12%) |
| 35,040 | dutch_power | 2,434,793,703 | 6,758,119 (0.28%) | 3,914,604 (0.16%) |

Brute force is O(n²) by construction. HOT-SAX and RRA are O(n²) only in the worst case; on
these signals they compute 0.1–1.7% of brute force's distances.

**Wall-clock, seconds, best of 6 (brute force: best of 5 on ecg0606 and stdb_308, of 2 on
mitdbx_108, of 3 on dutch_power).** For the three discord searches
this is the search alone, the time spent inside the nearest-neighbour search. The setup before
it (z-normalizing every window, building the SAX index or the RePair grammar) is listed
separately as *prep*. SAX via window and RePair are the standalone building blocks; RePair runs
over the SAX word string, not the raw series.

| n | dataset | SAX via window | RePair | brute-force search | HOT-SAX search | RRA search |
|------:|------------|------:|------:|------:|------:|------:|
| 2,299 | ecg0606 | 0.004 | 0.006 | 0.89 | 0.08 | 0.17 |
| 5,400 | stdb_308 | 0.009 | 0.016 | 3.24 | 1.02 | 1.73 |
| 21,600 | mitdbx_108 | 0.033 | 0.090 | 42.66 | 1.11 | 5.24 |
| 35,040 | dutch_power | 0.053 | 0.169 | 103.77 | 4.93 | 15.51 |
| | *prep, all four lengths* | | | *0.01–0.22* | *0.02–0.27* | *0.02–0.37* |

Every cell, and the `span_cache_mb=0` figures below, comes from the same session under the
load rules above. Brute force varied by up to 20% between runs: its three dutch_power runs took
104.0, 107.6 and 124.6 s (prep plus search). Every other cell varied by at most 4%, except one
of six RePair runs on mitdbx_108 (0.116 s against 0.090–0.091 s).

**Peak memory, MiB above baseline (`tracemalloc`):**

| n | dataset | SAX via window | RePair | brute-force | HOT-SAX | RRA |
|------:|------------|------:|------:|------:|------:|------:|
| 2,299 | ecg0606 | 1.4 | 0.8 | 3.9 | 4.2 | 8.1 |
| 5,400 | stdb_308 | 1.4 | 2.0 | 9.4 | 9.1 | 18.4 |
| 21,600 | mitdbx_108 | 1.7 | 7.2 | 38.0 | 36.1 | 71.8 |
| 35,040 | dutch_power | 1.9 | 11.5 | 62.2 | 58.7 | 121.3 |

SAX via window converts the windows in blocks of 32,768 values, and the arrays of one block
add about 1.3 MiB to its peak at every length.

For brute force and HOT-SAX the peak is the up-front table of z-normalized windows (about n ×
`win` floats, built once before the search), which is why the two are nearly equal. For RRA on the
longer series it is mostly the cache of z-normalized spans, which fills during the search and
holds one array per distinct (span, compared length) pair; the arrays of the distance block being
computed and the search's index of intervals add 2–7 MiB. The cache is capped by `span_cache_mb`
(default 256 MiB, so none of these rows hits the cap). With `span_cache_mb=0` RRA keeps no cache:
its peak is then 4.9 MiB on ecg0606 and 7.0 MiB on stdb_308 (the two longer rows were not
measured), and its search runs about 16 µs per distance, 3–5× slower. (The 6.6–8.8× in "What's
new" compares 2.1.0 with 2.0.1.)

**SAX-VSM (Cylinder-Bell-Funnel, 30 train / 900 test; wall-clock best of 3):**

| operation | wall-clock | peak memory |
|-----------|-----------:|------------:|
| `train_tfidf` + `classification_accuracy` (all 900 test series) | 0.18 s | 1.5 MiB |
| `optimize_parameters` (`max_iter=10`, leave-out CV) | 1.3 s | 1.6 MiB |

## What's new

**2.4.0** (December 2026, [PyPI](https://pypi.org/project/saxpy/)): faster RRA and SAX-VSM, with
the results of 2.3.0.

  * RRA computes its random-order distances in NumPy blocks: its discord search is 1.2–1.8× faster on the README's discord series (AMD Ryzen 9 5950X).
  * SAX-VSM computes each class's norm once per test set, and `cv_error` converts each training series once per call: classification on Cylinder-Bell-Funnel is about 7× faster and `optimize_parameters` 2.4× (AMD Ryzen 9 5950X).
  * A new section reports discord discovery on the UCR anomaly archive by RRA, HOT-SAX, three one-line detectors and aeon's MERLIN and MADRID; `benchmarks/ucr_anomaly.py` regenerates its table from result files in the repository.
  * `cv_error` issues a floating-point warning once per series per call, not once per fold, and replacing `cosine_distance` no longer affects SAX-VSM classification; the CHANGELOG lists these and a class-level patch of `random.Random.shuffle` that RRA's faster shuffle bypasses.

**2.3.0** (December 2026, [PyPI](https://pypi.org/project/saxpy/)): faster SAX conversion, with
the results of 2.2.0.

  * `sax_via_window` converts all windows together: 13–16× faster on the README's discord series, and SAX-VSM's `optimize_parameters` about 9× faster.
  * `paa` and `ts_to_string` work on whole arrays; a call on a very small input takes up to about 40 µs longer.
  * A new section compares saxpy's SAX conversion with sktime, tslearn, pyts and aeon.
  * Use `nr_strategy="none"` (the default) with RRA; see the CHANGELOG's known issue.

**2.2.0** (December 2026, [PyPI](https://pypi.org/project/saxpy/)): the low-level rules of
jmotif-sax 2.1.0 and jmotif-R 1.4.0, and stricter input checks.

  * NaN values are filled in by linear interpolation; `inf`, a series of NaN only and bad arguments raise an error.
  * Flat windows z-normalize to zeros; the alphabet cuts are the correctly rounded normal quantiles.
  * No discord is reported below `DISCORD_TOLERANCE` (1e-9). RePair breaks ties on the first occurrence, and RRA compares a candidate with every interval outside its exclusion zone.

Results change on many inputs; see the [CHANGELOG](https://github.com/seninp/saxpy/blob/master/CHANGELOG.md).

**2.1.0** (December 2026, [PyPI](https://pypi.org/project/saxpy/)): faster discord search.

  * HOT-SAX is 1.4–3.8× faster: the random-phase scan computes distances in blocks, with identical results on 1-D input. On multi-dimensional input the blocks kept the smallest per-dimension distance instead of the distance over the whole window, so 2.1.0's discords differ from 2.0.1's: on a 150 × 2 random walk (`default_rng(4242)`, w = 20, PAA 4, alphabet 4, `sax_type="independent"`) 2.0.1 gives (106, 7.535), (8, 6.827) and 2.1.0 gives (106, 4.117), (25, 3.624). 2.2.0 computes the whole-window distance again; see the CHANGELOG.
  * RRA is 6.6–8.8× faster than in 2.0.1 (measured for the 2.1.0 release): it caches z-normalized spans for the whole search, with identical results. The new `span_cache_mb` argument (default 256 MiB) caps the cache's memory; see §6.0.
  * HOT-SAX returns plain `float` distances.

Earlier releases are in [CHANGELOG.md](https://github.com/seninp/saxpy/blob/master/CHANGELOG.md).

## References

[1] Lin, J., Keogh, E., Patel, P., and Lonardi, S.,
[*Finding Motifs in Time Series*](https://web.archive.org/web/2021/http://cs.gmu.edu/~jessica/Lin_motif.pdf),
The 2nd Workshop on Temporal Data Mining, the 8th ACM Int'l Conference on KDD (2002)

[2] Patel, P., Keogh, E., Lin, J., Lonardi, S.,
[*Mining Motifs in Massive Time Series Databases*](https://web.archive.org/web/2021/http://www.cs.gmu.edu/~jessica/publications/motif_icdm02.pdf),
In Proc. ICDM (2002)

[3] Keogh, E., Lin, J., Fu, A.,
[*HOT SAX: Efficiently finding the most unusual time series subsequence*](https://www.cs.ucr.edu/~eamonn/HOT%20SAX%20%20long-ver.pdf),
In Proc. ICDM (2005)

[4] Mohammad, Y., Nishida T.,
[*Robust learning from demonstrations using multidimensional SAX*](https://ieeexplore.ieee.org/document/6987960),
2014 14th International Conference on Control, Automation and Systems (ICCAS 2014)

[5] Senin, P., and Malinchik, S.,
[*SAX-VSM: Interpretable Time Series Classification Using SAX and Vector Space Model*](https://csdl.ics.hawaii.edu/techreports/2013/13-05/13-05.pdf),
Data Mining (ICDM), 2013 IEEE 13th International Conference on, pp. 1175-1180 (2013)

[6] Salton, G., Wong, A., Yang, C.,
[*A vector space model for automatic indexing*](https://doi.org/10.1145/361219.361220),
Commun. ACM 18, 11, 613-620 (1975)

[7] Larsson, N.J., and Moffat, A.,
[*Offline dictionary-based compression*](https://ieeexplore.ieee.org/document/755679),
In Data Compression Conference (1999)

[8] Senin, P., Lin, J., Wang, X., Oates, T., Gandhi, S., Boedihardjo, A.P., Chen, C., Frankenstein, S.,
[*Time series anomaly discovery with grammar-based compression*](https://openproceedings.org/2015/conf/edbt/paper-155.pdf),
In Proc. of the International Conference on Extending Database Technology, EDBT (2015)

## Citing this work

For the SAX stack, discord search, and the SAX-VSM classifier, cite [5] (Senin & Malinchik, ICDM 2013).

For grammar-based pattern discovery (RePair, RRA), cite the [GrammarViz 3.0 paper](https://doi.org/10.1145/3051126): Senin, P., Lin, J., Wang, X., Oates, T., Gandhi, S., Boedihardjo, A.P., Chen, C., Frankenstein, S., [*GrammarViz 3.0: Interactive Discovery of Variable-Length Time Series Patterns*](https://github.com/csdl/techreports/blob/master/techreports/2017/17-04/17-04.pdf), ACM Trans. Knowl. Discov. Data, February 2018.

[[Click here for Citation BibTeX]](https://raw.githubusercontent.com/jMotif/SAX/master/citation.bib)

## Made with Aloha!
![Made with Aloha!](https://raw.githubusercontent.com/GrammarViz2/grammarviz2_src/master/src/resources/assets/aloha.jpg)
