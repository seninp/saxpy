# saxpy — SAX and the algorithms built on it, in Python

[![build](https://github.com/seninp/saxpy/actions/workflows/build.yml/badge.svg)](https://github.com/seninp/saxpy/actions/workflows/build.yml)
[![PyPI](https://img.shields.io/pypi/v/saxpy.svg)](https://pypi.org/project/saxpy/)
[![coverage](https://codecov.io/github/seninp/saxpy/graph/badge.svg?branch=master)](https://codecov.io/github/seninp/saxpy?branch=master)
[![License](https://img.shields.io/github/license/seninp/saxpy)](https://github.com/seninp/saxpy/blob/master/LICENSE)

saxpy converts time series to SAX words and runs the algorithms built on them: discord (anomaly)
discovery, grammar inference and classification. It is the Python reference implementation of the
jMotif SAX stack, released under
[GPL-2.0-only](https://github.com/seninp/saxpy/blob/master/LICENSE). It implements:

  * [SAX](#sax-conversion) (Symbolic Aggregate approXimation): discretizing a time series into a string, with [z-normalization](https://jmotif.github.io/sax-vsm_site/algorithm/znorm/) and [PAA](#paa) [1]
  * [HOT-SAX](#hot-sax-discords): exact time series discord (anomaly) discovery [3]
  * [RePair](#repair-grammars): grammar inference over the SAX representation [7]
  * [Sequitur](#sequitur-grammars): grammar inference that gives jmotif-gi's grammars [11]
  * [RRA](#rra-discords) (Rare Rule Anomaly): grammar-based, variable-length discord discovery built on RePair or Sequitur [8]
  * [SAX-VSM](#sax-vsm-classification): interpretable time series classification, with [discretization parameter optimization](#sax-vsm-parameter-search) [5]
  * [SAX-ENERGY, SAX-REPEAT and SAX-INDEPENDENT](#multi-dimensional-sax): SAX for multi-dimensional time series [4]

saxpy favours readable code and agreement with the R and Java implementations over speed. Use it to
read the algorithms, run experiments in Python, or reproduce results;
[jmotif-conformance](https://github.com/jMotif/jmotif-conformance) generates its golden expectations
from saxpy and checks R and Java against them. For large series or production throughput, use the
compiled implementations: jmotif-R or the Java libraries. saxpy does not implement EMMA [2], the
motif (recurrent pattern) counterpart to HOT-SAX, and does not plan to; use jmotif-sax for EMMA.

**The jMotif SAX stack:** [jmotif-sax](https://github.com/jMotif/SAX) (Java: SAX, HOT-SAX, EMMA) · [jmotif-gi](https://github.com/jMotif/GI) (Java: Sequitur, RePair) · [sax-vsm](https://github.com/jMotif/sax-vsm_classic) (Java: SAX-VSM) · [GrammarViz](https://github.com/GrammarViz2/grammarviz2_src) (Java: GUI, RRA) · [jmotif-R](https://github.com/jMotif/jmotif-R) (R) · **saxpy** (Python) · [jmotif-conformance](https://github.com/jMotif/jmotif-conformance) (shared tests)

**Contents:** [Install](#install) · [Quick start](#quick-start) · [Two kinds of use](#two-kinds-of-use) · [SAX in a nutshell](#sax-in-a-nutshell) · [Series in, answer out](#series-in-answer-out) · [Building blocks](#building-blocks) · [Cross-implementation alignment](#cross-implementation-alignment) · [Performance](#performance) ([other Python libraries](#comparison-with-other-python-libraries), [UCR anomaly archive](#discord-discovery-on-the-ucr-anomaly-archive)) · [Development](#development) ([contributing and support](#contributing-and-support), [latest release](#latest-release)) · [References](#references) · [Citing this work](#citing-this-work)

<!-- `ruff format` rewrites fenced Python blocks in Markdown; the next line keeps the examples as written. -->
<!-- fmt: off -->

## Install

```sh
pip install saxpy
```

saxpy requires **Python 3.10 or newer**; pip pulls in its dependencies (`numpy`, `scipy`,
`scikit-learn`).

The system Python on current macOS (Homebrew) and Debian/Ubuntu is
[externally managed](https://peps.python.org/pep-0668/), so a bare `pip install` fails there.
Install into a virtual environment; on Debian/Ubuntu, first run `sudo apt install python3-venv`:

```sh
python3 -m venv ~/venvs/saxpy
source ~/venvs/saxpy/bin/activate    # Windows: ~/venvs/saxpy\Scripts\activate
python -m pip install -U pip
pip install saxpy
python -c "import saxpy; print(saxpy.__version__)"    # 2.6.0
```

With [uv](https://docs.astral.sh/uv/): `uv venv`, activate it, then `uv pip install saxpy`.

The wheel includes the **ecg0606** ECG sample (`ecg0606_path()`). The UCR **Cylinder-Bell-Funnel**
(CBF) files used in the [SAX-VSM examples](#sax-vsm-classification) are only in the repository,
under `resources/data/cbf/`. To run those examples or to work on saxpy itself, clone the repository;
see [Development](#development).

## Quick start

With the venv activated, run in Python:

```python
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
```

### Imports

Every function in the table is also re-exported from the top-level package (`from saxpy import …`);
the examples below mostly import from the submodules. `saxpy.znorm` and `saxpy.paa`
are the functions, not the modules of the same name, even after a submodule import. To get a module,
use `importlib.import_module("saxpy.znorm")`.

| Task | Import |
|------|--------|
| Sample ECG path | `from saxpy import ecg0606_path` |
| NaN imputation | `from saxpy import interpolate_nan` |
| z-normalization | `from saxpy.znorm import znorm` |
| PAA | `from saxpy.paa import paa` |
| SAX string / sliding window | `from saxpy.sax import ts_to_string, sax_by_chunking, sax_via_window` |
| Alphabet breakpoints | `from saxpy.alphabet import cuts_for_asize` |
| HOT-SAX / brute-force discords | `from saxpy import find_discords_hotsax, find_discords_brute_force` |
| RePair grammar | `from saxpy.repair import str_to_repair_grammar` |
| Sequitur grammar | `from saxpy.sequitur import str_to_sequitur_grammar` |
| Grammar from a series | `from saxpy import series_to_grammar` |
| RRA discords | `from saxpy import find_discords_rra` |
| SAX-VSM classify | `from saxpy.saxvsm import load_ucr_data, train_tfidf, classify_series, classify_manyseries, classification_accuracy` |
| SAX-VSM bags / TF\*IDF | `from saxpy.saxvsm import series_to_wordbag, manyseries_to_wordbag, bags_to_tfidf, cosine_distance, class_for_bag, prepare_tfidf, check_bag, check_tfidf` |
| DIRECT parameter search | `from saxpy.saxvsm_optimize import optimize_parameters, cv_error` |

## Two kinds of use

**Series in, answer out.** You give a time series and the parameters. saxpy builds the words,
bags, model or grammar in between and returns the result. The functions of the first group of the
table, apart from `load_ucr_data` and `ecg0606_path`, fill in NaN and reject `inf`, as
[Missing and invalid values](#missing-and-invalid-values) describes, and raise `ValueError` on a
bad scalar argument, such as `znorm_threshold=0` or `grammar="RePair"`. A model that
`train_tfidf` built needs no check.

**Building blocks with your own objects.** You bring a bag, a model or a token string that you
made or read from a file, and call the lower-level functions. These do not check the bags and
models they get. Check an object from outside once, when it arrives: `check_bag` for a bag,
`check_tfidf` for a model (see [Your own bags and models](#your-own-bags-and-models)). The two
grammar functions check their token string themselves.

The In column of the series-in rows leaves out the window, PAA and alphabet sizes, which most of
them take.

| Function | In | Out |
|---|---|---|
| **Series in, answer out** | | |
| `find_discords_hotsax`, `find_discords_brute_force` | series | `[(position, distance), ...]` |
| `find_discords_rra` | series | list of `RRADiscord` |
| `series_to_grammar` | series | `{rule_id: GrammarRule}`, each rule with `spans` (`end` excluded) |
| `sax_via_window` | series | `{word: [start positions]}` |
| `sax_by_chunking` | series | one SAX string |
| `series_to_wordbag` | series | bag `{word: count}` |
| `manyseries_to_wordbag` | several series | one bag for all of them |
| `train_tfidf` | `{label: [series, ...]}` | model |
| `classify_series` | one series, model | label, or `None` if every class ties |
| `classify_manyseries` | list of series or 2-D array, model | list of labels |
| `classification_accuracy` | `{label: [series, ...]}`, model | fraction classified correctly |
| `optimize_parameters` | training series, labels | best window, PAA and alphabet sizes, and more |
| `cv_error` | training series, labels, (window, PAA, alphabet) | cross-validation error |
| `interpolate_nan` | series | float array with NaN filled in |
| `load_ucr_data`, `ecg0606_path` | path of a UCR file; nothing | `{label: [series, ...]}`; path of the ECG sample |
| **Building blocks** | | |
| `check_bag`, `check_tfidf` | bag; model | the argument, or `ValueError` |
| `prepare_tfidf` | model | prepared model, for repeated calls |
| `bags_to_tfidf` | `{label: bag}` | model |
| `cosine_distance` (deprecated name: `cosine_similarity`) | model, bag | `{label: distance}` |
| `class_for_bag` | `{label: distance}` | label with the smallest distance (first on ties) |
| `str_to_repair_grammar`, `str_to_sequitur_grammar` | token string | `{rule_id: GrammarRule}` |
| `znorm`, `paa` | values | z-normalized values; segment means |
| `ts_to_string`, `cuts_for_asize` | values, breakpoints; alphabet size | letters; breakpoints |

saxpy also exports `GrammarRule` (`RepairRule` is an earlier name), `RRADiscord` and
`DISCORD_TOLERANCE`.

```text
series --> find_discords_hotsax ------+--> [(position, distance), ...]
series --> find_discords_brute_force -+
series --> find_discords_rra ----------> [RRADiscord, ...]

series --> series_to_grammar --> {rule_id: rule}, rule.spans = [(start, end)]

{label: [series]} --> train_tfidf(...) --> model
     +-------------------------------------+
     +--> classify_series(series, model, ...) -------> label or None
     +--> classify_manyseries(rows, model, ...) -----> [label or None, ...]
     +--> classification_accuracy(test, model, ...) -> fraction correct

bag ----> check_bag ----> bags_to_tfidf({label: bag, ...}) --> model
model --> check_tfidf --> [prepare_tfidf] --> classify_series(...)
"tok tok" --> str_to_repair_grammar / str_to_sequitur_grammar --> rules

[ ]: a step you may leave out
```

## SAX in a nutshell

SAX transforms a sequence of rational numbers (a time series) into a sequence of letters (a
string). Here a 128-point time series is converted into an 8-letter word:

![SAX in a nutshell](https://raw.githubusercontent.com/jMotif/SAX/master/src/resources/sax_transform.png)

More about SAX:
[SAX overview by Jessica Lin](https://web.archive.org/web/2021/http://cs.gmu.edu/~jessica/sax.htm),
[Eamonn Keogh's SAX page](https://www.cs.ucr.edu/~eamonn/SAX.htm), and the
[SAX-VSM site's SAX page](https://jmotif.github.io/sax-vsm_site/algorithm/sax/).

## Series in, answer out

### Sliding window

To find anomalous (discord) and recurrent (motif) patterns, a time series is usually converted
to SAX with a sliding window. `sax_via_window` implements this:

```python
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
```

The result maps each SAX word to the start positions where it occurs, in order of first
occurrence (as IPython or Jupyter displays it):

```text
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
```

Most of the algorithms below build on `sax_via_window`. Its full signature:

```python
def sax_via_window(series, win_size, paa_size, alphabet_size=3,
                   nr_strategy='exact', znorm_threshold=0.01, sax_type='unidim')
```

`nr_strategy` is the numerosity reduction strategy, which collapses runs of identical or
near-identical consecutive words: `'exact'`, `'mindist'`, or `'none'` / `None` to keep every window.
`sax_type` selects the per-window strategy: `'unidim'` (the default, for 1-D series) or one of the
three multi-dimensional modes below, `'energy'`, `'repeat'` and `'independent'`. Any other value
raises `ValueError` listing the accepted ones; the match is case-sensitive, so `'EXACT'` raises too.

### Multi-dimensional SAX

For a multi-dimensional series (an `n x d` array of `n` timestamps over `d` dimensions),
`sax_type` selects how the dimensions are combined [4]:

  * `'independent'`: SAX-encode each dimension on its own and concatenate the per-dimension words;
  * `'energy'`: z-normalize across dimensions and aggregate the per-dimension energy;
  * `'repeat'`: run standard SAX per dimension, then k-means-cluster the multi-dimensional words into the requested alphabet.

For example, a 12-point, 2-dimensional series in the independent mode:

```python
import numpy as np
from saxpy.sax import sax_via_window

mts = np.column_stack([np.sin(np.linspace(0, 3, 12)),
                       np.cos(np.linspace(0, 3, 12))])

sax_via_window(mts, win_size=6, paa_size=3, alphabet_size=3,
               nr_strategy="none", znorm_threshold=0.01, sax_type="independent")
# defaultdict(list, {'abccba': [0, 1], 'acccba': [2], 'acbcba': [3], 'ccacba': [4], 'cbacba': [5, 6]})
```

Each six-letter word is the 3-letter word of dimension 0 followed by that of dimension 1.

Further reading: the paper that introduces these variants [4], and an open-access walkthrough of
SAX-REPEAT for multivariate series in §2.3 of [9].

### Missing and invalid values

These functions fill in NaN values before any other work: `sax_by_chunking`, `sax_via_window`,
`find_discords_brute_force`, `find_discords_hotsax`, `find_discords_rra`, `series_to_grammar`,
`series_to_wordbag`, `manyseries_to_wordbag`, `train_tfidf`, `classify_series`,
`classify_manyseries`, `classification_accuracy`, `cv_error` and `optimize_parameters`. A run of NaN
between two valid values becomes the straight line between them, and leading and trailing NaN take
the nearest valid value. The caller's array is not changed; a series with no valid value raises
`ValueError`. The series is converted to a float array first: `None` counts as NaN, and a string
raises `ValueError: series must be numeric, got 'nan' at index 0`.

The same functions reject `inf` and `-inf` before imputing, with
`ValueError: series must be finite, got Inf at index N` (or `-Inf`; N counts from 0, and a 2-D
series gives `(row, column)`). The building blocks `znorm`, `paa` and `ts_to_string` do not impute
and do not check for infinities: they take the values as given. `saxpy.interpolate_nan(series)`
applies both rules on its own:

```python
import numpy as np
from saxpy import interpolate_nan

interpolate_nan([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
# array([1., 1., 2., 3., 4., 4.])
```

The z-normalization threshold must be finite and > 0 in every function that takes one; 0, a negative
value, NaN or `inf` raises `ValueError`.

### HOT-SAX discords

`find_discords_hotsax` implements the HOT-SAX discord discovery algorithm:

```python
import numpy as np
from saxpy import find_discords_hotsax, ecg0606_path

dd = np.genfromtxt(ecg0606_path(), delimiter=",")
find_discords_hotsax(dd)
```

It returns the discords as `(position, nearest-neighbour distance)` pairs:

```text
[(430, 5.2790800061718395), (318, 4.175756357308694)]
```

Its signature:

```python
def find_discords_hotsax(series, win_size=100, num_discords=2, paa_size=3,
                         alphabet_size=3, znorm_threshold=0.01, sax_type='unidim',
                         random_state=None)
```

To verify discords or measure the HOT-SAX speed-up, saxpy also has a reference O(n²) brute-force
search,
`find_discords_brute_force(series, win_size, num_discords=2, znorm_threshold=0.01, random_state=None)`:

```python
import numpy as np
from saxpy import ecg0606_path
from saxpy.discord import find_discords_brute_force

dd = np.genfromtxt(ecg0606_path(), delimiter=",")
find_discords_brute_force(dd[100:500], 100, 2)
# [(73, 6.198555329625451), (219, 5.563692399101612)]
```

In HOT-SAX, `random_state` fixes the search order, and with it the number of distance calls; the
brute-force search accepts it but does not use it. The discords are the same for every seed, because
ties are broken on the lowest index. Both searches, and [RRA](#rra-discords), stop when the best
remaining nearest-neighbour distance is below `saxpy.DISCORD_TOLERANCE` (1e-9): every remaining
window then has a repeat, exact or within rounding error. They can therefore return fewer discords
than asked for, or none, and log one INFO line through `logging` when they stop there.

### Grammar from a time series

`str_to_repair_grammar` and `str_to_sequitur_grammar` take a space-separated token string, while
`sax_via_window` returns a `word -> positions` dict and a rule's `intervals` count tokens, not
series points. `series_to_grammar` runs the whole pipeline from a 1-D time series and adds each
rule's time-series `spans` as `(start, end)` pairs of Python `int` (`start` inclusive, `end`
exclusive; R0 has `spans == []`):

```python
import numpy as np
from saxpy import ecg0606_path, series_to_grammar

ecg = np.genfromtxt(ecg0606_path(), delimiter=",")
g = series_to_grammar(ecg, win_size=100, paa_size=4, alphabet_size=4, nr_strategy="exact")

top = sorted((r for rid, r in g.items() if rid), key=lambda r: (-len(r.spans), r.rule_id))[:3]
for r in top:
    print(f"R{r.rule_id}: {len(r.spans)} spans, {r.expanded_rule_string!r}, first {r.spans[0]}")

start, end = top[0].spans[0]
segment = ecg[start:end]  # 106 points: [75, 181)
```

which prints:

```text
R1: 25 spans, 'bbcb bccb', first (75, 181)
R2: 17 spans, 'bcbc ccbc', first (96, 205)
R3: 15 spans, 'adcc adbc', first (0, 111)
```

Under `"exact"` and `"mindist"` numerosity reduction a token stands for a run of windows, and each
span ends with the last window of its last token's run. These are the spans `find_discords_rra`
uses. `intervals` and `spans` count occurrences in the grammar's parse, not necessarily every
literal match of `expanded_rule_string`. Zero-coverage stretches (`rule_id == -1`) belong to
`find_discords_rra` and are not in the returned dict.

### RRA discords

The Rare Rule Anomaly (RRA) algorithm builds a RePair or Sequitur grammar over the SAX
representation, derives variable-length subsequences from the grammar rules, and searches them
rarest-first.
`find_discords_rra` implements it:

```python
import numpy as np
from saxpy import find_discords_rra, ecg0606_path

dd = np.genfromtxt(ecg0606_path(), delimiter=",")
find_discords_rra(dd, win_size=100, num_discords=2)
```

It returns a list of variable-length `RRADiscord` records with start and end positions and the
nearest-neighbour distance:

```text
[RRADiscord(rule_id=35, start=430, end=531, length=101, nn_distance=0.05258209490111305),
 RRADiscord(rule_id=8, start=315, end=418, length=103, nn_distance=0.041257250309891184)]
```

Its signature:

```python
def find_discords_rra(series, win_size, paa_size=3, alphabet_size=3,
                      nr_strategy="none", znorm_threshold=0.01, num_discords=2,
                      random_state=0, span_cache_mb=256, grammar="repair")
```

`nn_distance` is computed between z-normalized subsequences, so RRA, like HOT-SAX, compares shapes.
RRA divides the distance by the subsequence length, so that spans of different lengths can be
compared; HOT-SAX and brute force report the undivided distance. For the discord at 430, RRA reports
0.0526, a distance of 5.3108 over its 101 points; HOT-SAX reports 5.279 for its 100-point window.

A candidate's neighbours are all the other rule intervals whose start lies outside its exclusion
zone, `[start - length, end)`, whatever their rule or length. A grammar-rule interval is a candidate
only if an interval of its own length starts outside that zone; otherwise its nearest neighbour
would be a shorter or longer interval resampled to its length. Uncovered stretches (rule `-1`) that
are kept (see below) are exempt from this rule. On a periodic series the reported discord, if any,
is therefore the closest same-length match that is out of phase. For `sin(2 * pi * t / 50)` (600
points, window 50, PAA 4, alphabet 4, `"none"`) RRA reports [0, 51) at 0.0179: the closest interval
of length 51, [301, 352), is one sample out of phase.

RRA is exact over its candidate set; the candidates come from the grammar, so RRA can miss a discord
that brute force finds. The rarest-first search abandons a candidate only once it has a neighbour
closer than the best discord so far, so the reported discords and their `nn_distance` do not depend
on the search order or `random_state`.

RRA can report a stretch that no rule covers (rule `-1`) as a discord. Such stretches arise under
any strategy, where words that no rule holds leave points no rule occurrence covers. A stretch is a
candidate if it has at least max(2, PAA size) points and, if it touches the first or the last point,
at least the window's length: a shorter end stretch, compared with longer spans resampled to its
length, looks far from everything. On ecg0606 with window 100, PAA 8, alphabet 8 and `"none"`,
[0, 31) is one and is dropped, and the first discord is [378, 479). With window 100, PAA 4,
alphabet 4, HOT-SAX's top discord is [430, 530). RRA's two discords at those settings are
[431, 532) and [318, 419) under `"none"`, and [383, 494) and [670, 784) under `"exact"`. Under
`"mindist"` they are [449, 479), a stretch no rule covers, and [1455, 1595). `"none"` is the
default of `find_discords_rra` (`sax_via_window` defaults to `"exact"`). On an exact tie in
nearest-neighbour distance between an uncovered stretch and a rule interval, RRA reports the
stretch first, as GrammarViz and jmotif-R do.

`grammar` is `"repair"`, the default, or `"sequitur"`, in lower case. With `"sequitur"` the rules
come from [`str_to_sequitur_grammar`](#sequitur-grammars), as in GrammarViz, whose command line uses
Sequitur by default; the search is the same, and `rule_id` is a Sequitur rule number. On ecg0606 at
window 100, PAA 4, alphabet 4 the two discords are then [431, 532) and [318, 419) under `"none"`, as
with RePair; [419, 524) and [1715, 1874) under `"exact"`; and [475, 479), a stretch no rule covers,
and [966, 1151) under `"mindist"`. saxpy returns GrammarViz's discords on each of 1,269 settings
with 10 discords asked for, and on each of 552 more with 2, 3 and 10.

RRA compares the same grammar spans many times, so it caches each z-normalized span for the whole
search. `span_cache_mb` caps that cache (default 256 MiB); `0` disables it and `None` removes the
cap. The results are identical for every setting; only time and memory change.
[RRA span cache](#rra-span-cache) gives sizes and search times.

### SAX-VSM classification

SAX-VSM combines SAX with the vector space model [6]: it turns each training class into a single bag
of SAX words, weights the words with TF\*IDF, and assigns a new series to the class whose weight
vector is closest in cosine angle [5]. saxpy provides the building blocks (`series_to_wordbag`,
`manyseries_to_wordbag`, `bags_to_tfidf`, `cosine_distance`, `class_for_bag`) and a convenience
layer on top of them (`load_ucr_data`, `train_tfidf`, `classify_series`, `classify_manyseries`,
`classification_accuracy`). `classify_series` compares the cosines, so where two round to one
distance it can differ from `class_for_bag(cosine_distance(tfidf, bag))`.

On the CBF dataset in the repository (run from the clone's root directory):

```python
from saxpy.saxvsm import load_ucr_data, train_tfidf, classification_accuracy

# UCR/jMotif text format: class label in column 0, series values after.
train = load_ucr_data("resources/data/cbf/CBF_TRAIN")  # {'1': [...], '2': [...], '3': [...]}
test  = load_ucr_data("resources/data/cbf/CBF_TEST")

# build the per-class TF*IDF vectors, then score the test split
tfidf = train_tfidf(train, win_size=60, paa_size=8, alphabet_size=6,
                    nr_strategy="exact", znorm_threshold=0.01)
classification_accuracy(test, tfidf, 60, 8, 6, "exact", 0.01)
# 1.0  (all 900 test series classified correctly)
```

To get one predicted label per series in order (`None` where every class ties), use
`classify_manyseries`, which computes the model's class sums once per call and takes a list of
series or a 2-D array:

```python
import numpy as np
from saxpy.saxvsm import classify_manyseries

rows = np.loadtxt("resources/data/cbf/CBF_TEST")
labels = classify_manyseries(rows[:, 1:], tfidf, 60, 8, 6, "exact", 0.01)
```

`bags_to_tfidf` and `train_tfidf` take an optional `tf_scheme`: `"log1p"` (the default,
`ln(1 + tf)`) or `"smart"` (`1 + ln(tf)`);
[Cross-implementation alignment](#cross-implementation-alignment) explains the default.
`classify_series(series, tfidf, win_size, paa_size, ...)` classifies a single series and returns the
predicted label, or `None` when every class ties. For a bag or a model that saxpy did not build, see
[Your own bags and models](#your-own-bags-and-models).

### SAX-VSM parameter search

The window, PAA, and alphabet sizes are the hidden parameters of SAX-VSM. saxpy selects them with
the DIRECT global optimizer (`scipy.optimize.direct`), minimizing the cross-validation error on the
training set, as sax-vsm's DiRect sampler does and the jmotif-R README shows; saxpy's default is
leave-one-out. On the same CBF training set as above:

```python
import numpy as np
from saxpy.saxvsm import load_ucr_data
from saxpy.saxvsm_optimize import optimize_parameters

train = load_ucr_data("resources/data/cbf/CBF_TRAIN")
X = np.array([s for series in train.values() for s in series])
y = np.array([lbl for lbl, series in train.items() for _ in series])

optimize_parameters(X, y, max_iter=10, random_state=0)
# {'window_size': 65, 'paa_size': 12, 'alphabet_size': 4,
#  'cv_error': 0.0, 'evaluations': [...], 'nfev': 11}
```

With its defaults `optimize_parameters` is deterministic. Leave-one-out CV, the default
(`nfolds=None`), does not shuffle. With k folds, `random_state` (default `0`) fixes the split, so
every evaluation uses the same folds; pass `random_state=None` for new unseeded folds on each
evaluation. `cv_error(train_data, train_labels, params, ...)` scores a single parameter point.
saxpy, jmotif-R and sax-vsm can choose different parameters for the same data.

## Building blocks

### SAX conversion

Converting a time series of any length to SAX starts with the alphabet cuts. `cuts_for_asize`
returns the cuts for a normal alphabet, here of size 3:

```python
from saxpy.alphabet import cuts_for_asize
cuts_for_asize(3)
```

The leading `-inf` is the lower sentinel, so the array has `alphabet_size` entries:

```text
array([      -inf, -0.4307273,  0.4307273])
```

`ts_to_string` converts a z-normalized series to letters:

```python
import numpy as np
from saxpy.alphabet import cuts_for_asize
from saxpy.znorm import znorm
from saxpy.sax import ts_to_string

ts_to_string(znorm(np.array([-2, 0, 2, 0, -1])), cuts_for_asize(3))
```

which produces:

```text
'abcba'
```

### PAA

PAA (Piecewise Aggregate Approximation) is usually applied before SAX to reduce dimensionality
further. PAA splits the series into equal-sized segments and averages each one, so the example
above shrinks from five points to three letters:

```python
import numpy as np
from saxpy.znorm import znorm
from saxpy.paa import paa
from saxpy.sax import ts_to_string
from saxpy.alphabet import cuts_for_asize

dat = np.array([-2, 0, 2, 0, -1])
dat_paa_3 = paa(znorm(dat), 3)

ts_to_string(dat_paa_3, cuts_for_asize(3))
```

which produces:

```text
'acb'
```

`sax_by_chunking(series, paa_size, alphabet_size=3, znorm_threshold=0.01)` z-normalizes,
PAA-reduces, and discretizes in one call:

```python
import numpy as np
from saxpy.sax import sax_by_chunking

sax_by_chunking(np.array([-2., 0, 2, 0, -1, 1, 3, 1, 0]), paa_size=3, alphabet_size=3)
# 'bbc'
```

A window whose standard deviation is below `znorm_threshold` becomes zeros, so it gets the middle
letter (for an even alphabet, the letter above 0).

### RePair grammars

`str_to_repair_grammar` infers a RePair grammar from a space-delimited string of SAX words (or
other tokens) and returns a dict mapping `rule_id` to a `GrammarRule` (`RepairRule` is an earlier
name of the same class). Rule 0 (R0) is the compressed top-level string; the `rule_string` of any
other rule is the digram it replaces:

```python
from saxpy.repair import str_to_repair_grammar

g = str_to_repair_grammar("abc abc cba cba bac xxx abc abc cba cba bac")
g[0].rule_string           # 'R4 xxx R4'
g[4].rule_string           # 'R3 bac'
g[4].expanded_rule_string  # 'abc abc cba cba bac'
```

RePair is lossless: expanding R0 reproduces the input, and R0 has no repeated digram. The algorithm
repeatedly replaces the most frequent digram with a new rule, taking its occurrences left to right:
`a a a` becomes `R1 a`. When several digrams tie for the highest frequency, saxpy replaces first the
one that occurs first in the string. jmotif-gi 2.2.0 and jmotif-R 1.4.0 break ties the same way.
jmotif-gi 2.1.1, and jmotif-R 1.3.3 and earlier, break ties in hash-table order, so on tie-heavy
inputs they can produce different rule ids and rule counts from the same SAX string; with those
releases, treat `rule_id` as local to one implementation. jmotif-gi 2.1.1 also substitutes left to
right, and on inputs without ties its grammars equal saxpy's.

As jmotif-gi does, the function raises `ValueError` for a token that contains `R`, `$` or a
backslash, or is an integer of 100000 or more: RePair would read `R1` as the name of rule R1. A
SAX word is never such a token.

Use one space between tokens. A leading, trailing or repeated space raises `ValueError` before
the token check. The message gives the character position from 0, pointing to the second
space of a pair. Tabs and newlines stay in their token. The empty string gives only R0.

### Sequitur grammars

`str_to_sequitur_grammar` infers a Sequitur grammar [11] from the same kind of string and returns
it in the same form, a dict mapping `rule_id` to a `GrammarRule`:

```python
from saxpy.sequitur import str_to_sequitur_grammar

g = str_to_sequitur_grammar("a b c d b c a b c d b c")
g[0].rule_string           # 'R1 R1'
g[1].rule_string           # 'a R2 d R2'
g[1].expanded_rule_string  # 'a b c d b c'
g[1].occurrences           # [0, 6]
g[1].intervals             # [(0, 5), (6, 11)]
g[2].rule_string           # 'b c'
g[2].occurrences           # [1, 4, 7, 10]
```

Sequitur reads the tokens once, left to right. When the last two symbols have occurred before as a
digram, the name of one rule replaces both occurrences, and a rule that is then named only once is
put back in place of its name, so a right-hand side can hold more than two symbols. The function is
a port of jmotif-gi's Sequitur and gives the grammar of jmotif-gi 2.2.0 for the same tokens: the
same rules, rule numbers and occurrences. Rules are numbered in the order in which R0, then R1, and
so on, first name them, so a rule can name a rule with a higher number; RePair numbers rules in the
order it creates them. `occurrences` holds every copy of a rule in the parse of the input: R2 above
is named twice in R1, which occurs twice, so it has four. R0 is reported as RePair's R0.

Sequitur as published keeps two properties: no digram occurs twice in the grammar, and every rule is
named at least twice. jmotif-gi's Sequitur guarantees neither (GI#56), and this port follows it.
jmotif-gi does not index the digram formed where a rule's body is put back in place of its name. In
a run `x x x` it indexes one of the two overlapping pairs, and when that pair is replaced it does
not index the other. For `a b a a b a b a` the grammar is R0 → `R1 R1 b a`, R1 → `a b a`, with the
digram `b a` in both rules. In the grammars of five SAX strings of ecg0606, 5 to 12 digrams occur
twice; of 4,000 random strings, 462 have such a digram and 8 a rule named once. Every grammar
expands to its input.

It checks spaces and reserved tokens in the same order as `str_to_repair_grammar`.

### Your own bags and models

A bag is `{word: count}` and a model `{"classes": [...], "vectors": {word: [one weight per
class]}}`. A word is a non-empty ASCII `str`, and a count in a bag a non-negative `int`, both of
the built-in types. `check_bag(bag)` and `check_tfidf(tfidf)` return their argument or raise
`ValueError` naming the first bad word, or the first bad count when the words pass; `check_tfidf`
checks only the words. `classify_series` and `cosine_distance` compute the class sums of the model
on every call; for repeated calls, prepare the model once (`ready = prepare_tfidf(tfidf)`) and
pass `ready` in place of `tfidf`. The prepared object is for the SAX-VSM functions only (no
indexing, no JSON; keep the `dict` for saving), and `prepare_tfidf` raises `ValueError` if the
model cannot be prepared.

A model saved as JSON and read back (run from the clone's root directory):

```python
import json
import numpy as np
from saxpy import (load_ucr_data, train_tfidf, classify_manyseries, bags_to_tfidf,
                   check_bag, check_tfidf, prepare_tfidf)

train = load_ucr_data("resources/data/cbf/CBF_TRAIN")
tfidf = train_tfidf(train, win_size=60, paa_size=8, alphabet_size=6,
                    nr_strategy="exact", znorm_threshold=0.01)
with open("cbf-model.json", "w") as f:
    json.dump(tfidf, f)

with open("cbf-model.json") as f:
    model = prepare_tfidf(check_tfidf(json.load(f)))
rows = np.loadtxt("resources/data/cbf/CBF_TEST")
labels = classify_manyseries(rows[:, 1:], model, 60, 8, 6, "exact", 0.01)
print(labels[:5])  # ['2', '2', '1', '2', '2']
print(sum(label == str(int(y)) for label, y in zip(labels, rows[:, 0])))  # 900
```

`bags_to_tfidf` takes a bad bag without an error; `check_bag` names the first bad word:

```python
bad = {"abc": 2.5, "é": 1}
sorted(bags_to_tfidf({"1": bad, "2": {"cd": 1}})["vectors"])
# ['abc', 'cd', 'é']
check_bag(bad)
# ValueError: bag words must be non-empty ASCII str, got 'é'
```

## Cross-implementation alignment

saxpy 2.2.0 and later, jmotif-sax 2.1.0 and jmotif-R 1.4.0 follow the same rules in the lowest-level
steps (z-normalization, PAA segment means, Gaussian breakpoints, symbol assignment) and in discord
search:

  * z-normalization uses the **population** standard deviation (divide by `n`), the Matrix Profile / MASS convention; saxpy and jmotif-sax 2.1.0 compute it with the corrected two-pass formula `(sum(d²) - sum(d)² / n) / n`;
  * a window whose standard deviation is below `znorm_threshold`, or is NaN, becomes zeros;
  * univariate z-normalization and PAA use left-to-right **sequential summation**, as jmotif-R (`_paa2`, `_znorm`) and jmotif-sax (`TSProcessor.paa`, `TSProcessor.znorm`) do, rather than NumPy pairwise reductions, so a PAA segment mean near zero gets the same symbol in every implementation;
  * PAA uses **fractional** segment boundaries (a sample straddling a segment edge is split by overlap);
  * the breakpoints are the same 190 doubles, bit for bit: jmotif-sax 2.1.0 and jmotif-R 1.4.0 hard-code the literals saxpy has;
  * a value exactly on a breakpoint maps to the symbol **above** the cut;
  * NaN values are filled in, and `inf` or `-inf` rejected first, as under [Missing and invalid values](#missing-and-invalid-values): the fill uses the same arithmetic (`x[i0] + (x[i1] - x[i0]) * (k - i0) / (i1 - i0)`, in that order), so the imputed values are bit-equal, and the error message is the same;
  * distance-based discord search compares **z-normalized** subsequences: brute force, HOT-SAX and RRA add the squared differences left to right and take the square root last, as jmotif-sax (`EuclideanDistance`, `HOTSAXImplementation`) and GrammarViz 3.1.0 RRA do, so brute-force and HOT-SAX distances have the bits of jmotif-sax 2.1.0; saxpy sums a multi-dimensional window time point by time point, dimensions in order (jmotif-sax has no multi-dimensional discord search);
  * HOT-SAX and brute force break distance ties on the lowest index, and no search reports a discord below the 1e-9 tolerance ([HOT-SAX discords](#hot-sax-discords)).

jmotif-sax 2.0.3 and jmotif-R 1.3.3, and earlier releases, do not follow all of these rules.

Higher layers can differ in detail. [RePair grammars](#repair-grammars) gives the tie-breaking by
release. jmotif-R 1.3.3 substitutes RePair occurrences right to left, which can shift a
variable-length RRA span by one index relative to saxpy and GrammarViz while overlapping the same
HOT-SAX region, so the conformance suite checks overlap rather than exact span boundaries. jmotif-R
1.4.0 substitutes left to right (jmotif-R#54).

jmotif-R 1.4.0 and GrammarViz 3.1.0 adopt the exclusion-zone rule and the same-length candidate rule
of [RRA discords](#rra-discords). jmotif-R 1.3.3 and GrammarViz 3.0.7 skip every interval that
starts where an already compared interval starts, as saxpy 2.1.0 did, so their RRA discords can
differ from saxpy's.

Under `"exact"` and `"mindist"` numerosity reduction, saxpy 2.5.0 and later, and jmotif-gi 2.2.0,
end a rule occurrence where its run of windows ends; jmotif-R 1.4.0 ends it at the first window of
its last word, so RePair intervals and RRA results differ there. With `"none"` their RePair
intervals agree. jmotif-R 1.4.0 and GrammarViz 3.1.0 keep a stretch no rule covers at a series end
if it has max(2, PAA size) points, where saxpy also asks for the window's length, so their RRA
discords can differ from saxpy's under every strategy.

`str_to_sequitur_grammar` gives the Sequitur grammar of jmotif-gi 2.2.0. On the 24,049 strings
compared (4.2 million tokens: hand-written, random and constructed strings, and SAX strings of up to
536,577 words) the rules, rule numbers and occurrences are the same. With `grammar="sequitur"`,
`find_discords_rra` returns the discords of GrammarViz's Sequitur path on the 11 settings compared
(ecg0606, three random walks and a sine with a bump, under `"none"`, `"exact"` and `"mindist"`): the
same top three spans, the same rule number for every discord that is a rule interval, and the same
distances to the last bit. The comparison used GrammarViz's master after 3.1.0 (2d00ae8), which asks
for the window's length at a series end, as saxpy does. The wider comparison under
[RRA discords](#rra-discords) gives the same discords too.

SAX-VSM uses the same TF\*IDF weight in saxpy, jmotif-R (1.3.3 and 1.4.0) and sax-vsm 2.1.2: **log1p
term frequency, `ln(1 + tf)`, with a natural-log IDF, `ln(N / df)`**. In a cross-implementation
study on CBF, Gun_Point, Coffee, Beef, OSULeaf, and Adiac, `log1p` tied or beat the SMART scheme
(`1 + ln(tf)`, `log10` IDF, which sax-vsm used before 2.0.0) at the tuned parameters on every
dataset. On CBF all three implementations classify 900/900 test series correctly at window 60, PAA
8, alphabet 6, with `"exact"` numerosity reduction.

[jmotif-conformance](https://github.com/jMotif/jmotif-conformance) holds the shared test cases
and the details.

## Performance

The tables of the first four subsections are written by hand; the three blocks stamped "Generated"
are rewritten in place by the scripts their stamps name.

The discord tables (Distance calls, Wall-clock time, Peak memory) share one setup. Each row is a
recorded, non-periodic signal of that length, discretized with window 100, PAA 4, alphabet 4, and
searched for two discords with `random_state=0`; a tiled or exactly repeated signal makes discord
search pathological. Each length is a different signal, so the rows do not form a scaling curve.
Measured on an AMD Ryzen 9 5950X (one core, Python 3.13, NumPy 2.5) with a harness that is not in
the repository.
[`benchmarks/discord_bench.py`](https://github.com/seninp/saxpy/blob/master/benchmarks/discord_bench.py)
prints the same tables, without the Sequitur column, and reproduces the distance counts. The tables
were measured on 2026-12-17 on the changes released as 2.4.0: one benchmark process at a time (each
discord timing in a process of its own), pinned to one core with single-threaded BLAS, and each run
started at a 1-minute load average below 2 (it was 1.0–1.6).

### Distance calls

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

That spread of up to about 100× per distance is larger than the differences between the algorithms
at these sizes, so wall-clock time ranks implementation styles rather than algorithms. At
n = 21,600, for example, RRA computes 0.12% of brute force's distances but takes about 10% of its
search time (5.2 s vs 42.7 s). The per-distance figures, the 100× and the 10% are rounded to one
significant digit. Compare algorithms by distance calls; use wall-clock time to estimate how long a
job takes in saxpy.

Distance calls (share of brute force in parentheses):

| n | dataset | brute-force | HOT-SAX | RRA |
|------:|------------|------------:|--------:|----:|
| 2,299 | ecg0606 | 9,242,200 | 50,328 (0.54%) | 37,379 (0.40%) |
| 5,400 | stdb_308 | 55,146,303 | 926,574 (1.7%) | 549,034 (1.0%) |
| 21,600 | mitdbx_108 | 920,307,303 | 1,206,856 (0.13%) | 1,078,406 (0.12%) |
| 35,040 | dutch_power | 2,434,793,703 | 6,758,119 (0.28%) | 3,914,604 (0.16%) |

Brute force is O(n²) by construction; HOT-SAX and RRA are O(n²) only in the worst case.

### Wall-clock time

Seconds, best of 6 (brute force: best of 5 on ecg0606 and stdb_308, of 2 on mitdbx_108, of 3 on
dutch_power). For the three discord searches this is the search alone, the time spent inside the
nearest-neighbour search. The setup before it (z-normalizing every window, building the SAX index or
the RePair grammar) is listed separately as *prep*. SAX via window, RePair and Sequitur are the
standalone building blocks; RePair and Sequitur run over the SAX word string, not the raw series.

| n | dataset | SAX via window | RePair | Sequitur | brute-force search | HOT-SAX search | RRA search |
|------:|------------|------:|------:|------:|------:|------:|------:|
| 2,299 | ecg0606 | 0.004 | 0.006 | 0.003 | 0.89 | 0.08 | 0.17 |
| 5,400 | stdb_308 | 0.009 | 0.016 | 0.007 | 3.24 | 1.02 | 1.73 |
| 21,600 | mitdbx_108 | 0.033 | 0.090 | 0.028 | 42.66 | 1.11 | 5.24 |
| 35,040 | dutch_power | 0.053 | 0.169 | 0.046 | 103.77 | 4.93 | 15.51 |
| | *prep, all four lengths* | | | | *0.01–0.22* | *0.02–0.27* | *0.02–0.37* |

Every cell but the Sequitur column, and the `span_cache_mb=0` figures below, comes from the same
session under the load rules above. The Sequitur column was measured on 2026-12-21 on the change
that adds `str_to_sequitur_grammar`: best of 6 in one process pinned to one core, Python 3.13, at
a 1-minute load average of 2.2. RePair, timed in that process, took 0.006, 0.015, 0.094 and
0.153 s. Brute force varied by up to 20% between runs: its three dutch_power runs took
104.0, 107.6 and 124.6 s (prep plus search). Every other cell varied by at most 4%, except one
of six RePair runs on mitdbx_108 (0.116 s against 0.090–0.091 s).

### Peak memory

MiB above baseline (`tracemalloc`):

| n | dataset | SAX via window | RePair | brute-force | HOT-SAX | RRA |
|------:|------------|------:|------:|------:|------:|------:|
| 2,299 | ecg0606 | 1.4 | 0.8 | 3.9 | 4.2 | 8.1 |
| 5,400 | stdb_308 | 1.4 | 2.0 | 9.4 | 9.1 | 18.4 |
| 21,600 | mitdbx_108 | 1.7 | 7.2 | 38.0 | 36.1 | 71.8 |
| 35,040 | dutch_power | 1.9 | 11.5 | 62.2 | 58.7 | 121.3 |

SAX via window converts the windows in blocks of 32,768 values, and the arrays of one block
add about 1.3 MiB to its peak at every length.

Brute force and HOT-SAX build the same up-front table of z-normalized windows (n × `win` floats,
26.7 MiB for dutch_power), so their peaks are nearly equal: 2.2 to 2.5 times the table, because the
table and the per-window arrays it is built from exist together. Brute force also makes a transposed
copy of the table, once the per-window arrays are gone. For RRA on the longer series the peak is
mostly the cache of z-normalized spans, which fills during the search and holds one array per
distinct (span, compared length) pair; the arrays of the distance block being computed and the
search's index of intervals add 2–7 MiB. None of these rows reaches the `span_cache_mb` cap. With
`span_cache_mb=0` RRA keeps no cache: its peak is then 4.9 MiB on ecg0606 and 7.0 MiB on stdb_308
(the two longer rows were not measured), and its search runs about 16 µs per distance, 3–5× slower.

### SAX-VSM time and memory

CBF, 30 train / 900 test; wall-clock best of 3:

| operation | wall-clock | peak memory |
|-----------|-----------:|------------:|
| `train_tfidf` + `classification_accuracy` (all 900 test series) | 0.18 s | 1.5 MiB |
| `optimize_parameters` (`max_iter=10`, leave-one-out CV) | 1.3 s | 1.6 MiB |

### RRA span cache

[`benchmarks/span_budget.py`](https://github.com/seninp/saxpy/blob/master/benchmarks/span_budget.py)
measures the search time at several values of `span_cache_mb` (see [RRA discords](#rra-discords)),
all in one run, and checks that each budget finds the same discords:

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

The cache grows only to what the search needs, about 2.5–3 KiB per series point (12.8 MiB for
stdb_308 at n = 5,400, 104 MiB for dutch_power at n = 35,040). When the cap is reached, stored spans
are still reused and new ones are computed on every call. The search speeds up once the budget
covers about half of the cache it would fill. At 3 KiB per point the default covers the whole cache
up to roughly 85,000 points. For a longer series, raise the cap if the memory is available;
otherwise the search is slower and finds the same discords.

### Comparison with other Python libraries

sktime, tslearn, pyts and aeon also convert time series to SAX words. On the table's random series
whose length is a multiple of the word size, all four gave saxpy's words when called as the line
under the table says. They differ from saxpy, and from one another, in the cases listed after the
table, so a check of saxpy against one of them can show other words for the same series. Each case
holds for the versions named above the table.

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
measures the numeric cells and reads most feature rows from the installed libraries. Three things
are written into the script from a reading of the libraries' source: the saxpy column, the discord
row, and the SAX-VSM cells of tslearn and aeon. The libraries are not dependencies of saxpy; the
script's docstring gives the command that runs it in a throwaway environment.

### Discord discovery on the UCR anomaly archive

The UCR Time Series Anomaly Archive [10] (`UCR_TimeSeriesAnomalyDatasets2021.zip` from
<https://www.cs.ucr.edu/~eamonn/time_series_data_2018/>) holds 250 univariate series. Each has one
labelled anomaly, after a training prefix whose end the file name gives. Each method gives one
answer for a series, a point in the test region (the points after the prefix). By Wu and Keogh's
rule for the archive, an answer P is right if
min(begin − L, begin − 100) < P < max(end + L, end + 100), where begin and end are the bounds of the
labelled anomaly, also from the file name, and L = end − begin + 1.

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

The saxpy rows ran at commit 5040373, which has the code of 2.3.0 under the version 2.2.0 that the
stamp shows. RRA in 2.4.0 gives the same answers and is 1.2–1.8× faster, so RRA calls counted as not
finished may finish within 600 s with 2.4.0. The RRA rows predate 2.5.0 and have not been rerun: its
rules (CHANGELOG, 2.5.0) can change results under `"exact"` and, at a series end or on a tie, under
`"none"`.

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
runs the methods, reruns single calls and generates the block. Neither the archive nor aeon is a
dependency of saxpy; the script's docstring gives the archive's checksum and the commands, with aeon
in a throwaway environment. The block's input files (the main run's results, the reruns and their
environments) are in
[`benchmarks/results/ucr-anomaly/`](https://github.com/seninp/saxpy/tree/master/benchmarks/results/ucr-anomaly),
and `tests/test_ucr_anomaly_report.py` regenerates the block from them.

## Development

The project uses [uv](https://docs.astral.sh/uv/) for environments and packaging
(PEP 621 `pyproject.toml`, Hatchling build backend). From a clone:

```sh
uv sync                 # create .venv and install saxpy + dev tools
uv run pytest           # run the test suite (unit tests + doctests)
uv run ruff check       # lint
uv run ruff format      # format
uv run mypy saxpy benchmarks   # type-check
```

`uv run --python 3.10 pytest` (or 3.11 to 3.15) runs the tests on another supported interpreter;
`uv build` writes a wheel and an sdist to `dist/`; `uv run pre-commit install` enables the
pre-commit hooks (ruff, mypy on `saxpy/`, and file checks).

### Contributing and support

Report a bug or ask a question in the [issue tracker](https://github.com/seninp/saxpy/issues).
[CONTRIBUTING.md](https://github.com/seninp/saxpy/blob/master/CONTRIBUTING.md) says what a
bug report and a pull request need.

### Latest release

**2.6.0** (2027-01-02)

- Results change: SAX-VSM computes the cosine and picks the class as sax-vsm_classic and jmotif-R
  do, so a label can change where classes tie or nearly tie. SAX-REPEAT gives `a` to the
  lexicographically smallest k-means centroid, so a word can change by a permutation of its letters.
  `load_ucr_data` reads an empty field between commas as NaN. `read_ucr_data`, now deprecated, calls
  it, so its classes can merge or split. Under NumPy 2.x a `np.float32` or `np.float16`
  `znorm_threshold` acts as `float(znorm_threshold)`, as under NumPy 1.x.
- Now an error: a boolean `win_size`, one below 1 in `"energy"` mode, or one longer than a series,
  in `sax_via_window` and SAX-VSM (2.5.0 skipped a shorter series in training and counted it a miss
  in accuracy); a one-element-array `znorm_threshold` under NumPy 2.4–2.6 (pass a number); a
  reserved rule-name token in `str_to_repair_grammar`; a leading, trailing or repeated space in the
  string given to either grammar function; an empty label in `load_ucr_data`, a missing or nonfinite
  one in `read_ucr_data`; `span_cache_mb=nan` in `find_discords_rra`; inputs of different lengths,
  or a negative or NaN `upper_limit`, in `early_abandoned_euclidean`.
- Fixes: a NumPy integer `win_size` gives the results of the Python `int`; `cv_error` and
  `optimize_parameters` accept series of different lengths, and `cv_error` scores an over-length
  window 1.0; SAX-VSM accepts one-point series; R0 of `""` has the interval `(0, 0)`.
- New: `series_to_grammar` (RePair or Sequitur, with time-series `spans`), `classify_manyseries`,
  `prepare_tfidf`, `check_bag` and `check_tfidf`; `saxpy` exports `class_for_bag`.
- Faster: `classify_series` with a `prepare_tfidf` model, about 8× on CBF; `str_to_repair_grammar`,
  12× on a 536,577-token string; `sax_via_window` with a `np.float32` threshold, 16×.

Details and earlier releases:
[CHANGELOG.md](https://github.com/seninp/saxpy/blob/master/CHANGELOG.md).

## References

[1] Lin, J., Keogh, E., Lonardi, S., Patel, P., *Finding Motifs in Time Series*, 2nd Workshop on Temporal Data Mining, at the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, Edmonton, Alberta, Canada, 2002. https://web.archive.org/web/2021/http://cs.gmu.edu/~jessica/Lin_motif.pdf

[2] Patel, P., Keogh, E., Lin, J., Lonardi, S., *Mining motifs in massive time series databases*, 2002 IEEE International Conference on Data Mining (ICDM 2002), 370–377, 2002. https://doi.org/10.1109/ICDM.2002.1183925

[3] Keogh, E., Lin, J., Fu, A., *HOT SAX: Efficiently Finding the Most Unusual Time Series Subsequence*, Fifth IEEE International Conference on Data Mining (ICDM'05), 226–233, 2005. https://doi.org/10.1109/ICDM.2005.79

[4] Mohammad, Y., Nishida, T., *Robust learning from demonstrations using multidimensional SAX*, 2014 14th International Conference on Control, Automation and Systems (ICCAS 2014), 64–71, 2014. https://doi.org/10.1109/ICCAS.2014.6987960

[5] Senin, P., Malinchik, S., *SAX-VSM: Interpretable Time Series Classification Using SAX and Vector Space Model*, 2013 IEEE 13th International Conference on Data Mining, 1175–1180, 2013. https://doi.org/10.1109/ICDM.2013.52

[6] Salton, G., Wong, A., Yang, C.S., *A vector space model for automatic indexing*, Communications of the ACM, 18(11), 613–620, 1975. https://doi.org/10.1145/361219.361220

[7] Larsson, N.J., Moffat, A., *Offline dictionary-based compression*, Proceedings DCC'99 Data Compression Conference, 296–305, 1999. https://doi.org/10.1109/DCC.1999.755679

[8] Senin, P., Lin, J., Wang, X., Oates, T., Gandhi, S., Boedihardjo, A.P., Chen, C., Frankenstein, S., *Time series anomaly discovery with grammar-based compression*, Proceedings of the 18th International Conference on Extending Database Technology (EDBT), 481–492, 2015. https://doi.org/10.5441/002/edbt.2015.42

[9] Figueirêdo, I., Guarieiro, L.L.N., Nascimento, E.G.S., *Multivariate Real Time Series Data Using Six Unsupervised Machine Learning Algorithms*, in Brain-Computer Interface, IntechOpen, 2022. https://doi.org/10.5772/intechopen.94944

[10] Wu, R., Keogh, E., *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress*, IEEE Transactions on Knowledge and Data Engineering, 2021. https://doi.org/10.1109/TKDE.2021.3112126

[11] Nevill-Manning, C.G., Witten, I.H., *Identifying Hierarchical Structure in Sequences: A Linear-Time Algorithm*, Journal of Artificial Intelligence Research, 7, 67–82, 1997. https://doi.org/10.1613/jair.374. saxpy's Sequitur is a port of jmotif-gi's, which is Eibe Frank's Java port of Sequitur (copyright 1997 Eibe Frank, GPL version 2 or later), adapted to SAX words for jMotif by Manfred Lerner and Pavel Senin.

## Citing this work

For the SAX stack, discord search, and the SAX-VSM classifier, cite [5] (Senin & Malinchik, ICDM
2013).

For grammar-based pattern discovery (RePair, Sequitur, RRA), cite the GrammarViz 3.0 paper: Senin,
P., Lin, J., Wang, X., Oates, T., Gandhi, S., Boedihardjo, A.P., Chen, C., Frankenstein, S.,
*GrammarViz 3.0: Interactive Discovery of Variable-Length Time Series Patterns*, ACM Transactions on
Knowledge Discovery from Data, 12(1), 1–28, 2018. https://doi.org/10.1145/3051126

[BibTeX for the GrammarViz 3.0 paper](https://raw.githubusercontent.com/jMotif/SAX/master/citation.bib)

## Made with Aloha!
![Made with Aloha!](https://raw.githubusercontent.com/GrammarViz2/grammarviz2_src/master/src/resources/assets/aloha.jpg)
