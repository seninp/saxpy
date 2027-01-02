"""Implements VSM."""

import math
from decimal import Decimal, InvalidOperation

import numpy as np

from saxpy.impute import _impute, _impute_each
from saxpy.sax import sax_via_window
from saxpy.znorm import _check_znorm_threshold


def series_to_wordbag(
    series, win_size, paa_size, alphabet_size=3, nr_strategy="exact", znorm_threshold=0.01
):
    """VSM implementation.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``.
    """
    _check_znorm_threshold(znorm_threshold)
    series = _impute(series)
    sax = sax_via_window(
        series,
        win_size,
        paa_size,
        alphabet_size=alphabet_size,
        nr_strategy=nr_strategy,
        znorm_threshold=znorm_threshold,
    )

    # convert the dict to a wordbag
    frequencies = {}
    for k, v in sax.items():
        frequencies[k] = len(v)
    return frequencies


def manyseries_to_wordbag(
    series_npmatrix, win_size, paa_size, alphabet_size=3, nr_strategy="exact", znorm_threshold=0.01
):
    """VSM implementation.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``.
    """
    _check_znorm_threshold(znorm_threshold)
    series_npmatrix = _impute_each(series_npmatrix)
    # a list, not a generator: a StopIteration from a conversion must leave as StopIteration
    return _merge_bags(
        [
            series_to_wordbag(
                np.atleast_1d(np.squeeze(np.asarray(row))),
                win_size,
                paa_size,
                alphabet_size,
                nr_strategy,
                znorm_threshold,
            )
            for row in series_npmatrix
        ]
    )


def _merge_bags(bags):
    """Sum word bags in order; each word keeps the position of its first appearance."""
    frequencies = {}
    for bag in bags:
        for k, v in bag.items():
            if k in frequencies:
                frequencies[k] += v
            else:
                frequencies[k] = v
    return frequencies


def _term_frequency(count, tf_scheme):
    """Term-frequency weighting for a single (word, class) raw ``count``.

    Cross-implementation note: SAX-VSM impls historically disagreed on the TF
    transform. As of ``sax-vsm_classic`` 2.0.0, Java, saxpy, and jmotif-R all
    default to ``log1p`` (``ln(1 + tf)``). ``smart`` (``1 + ln(tf)``, the SMART
    ``ltc`` log-TF) remains available for experiments and matches pre-2.0.0 Java
    releases. The schemes are not a uniform scalar of each other, so they can
    change which class wins. The IDF base (``ln`` here) is a uniform per-word
    factor and is cosine-invariant, so it never affects classification.
    """
    if tf_scheme == "log1p":
        return np.log(1 + count)
    if tf_scheme == "smart":
        return 1.0 + np.log(count)
    raise ValueError(f"unknown tf_scheme {tf_scheme!r}; expected 'log1p' or 'smart'")


def _check_words(words, name):
    if not (set(map(type, words)) <= {str} and "" not in words and all(map(str.isascii, words))):
        bad = next(w for w in words if type(w) is not str or not w or not w.isascii())
        raise ValueError(f"{name} words must be non-empty ASCII str, got {bad!r}")


def check_bag(bag):
    """Check ``bag`` and return it.

    Raises ``ValueError`` unless every word of ``bag`` is a non-empty ASCII ``str`` and every
    count a non-negative ``int``. Both are the built-in types: ``np.str_``, ``bool`` and
    ``np.int64`` are refused. All words are checked before any count, so the error names the
    first bad word, or the first bad count when the words pass.

    The SAX-VSM functions do not check the bags they are given. A bag from
    :func:`series_to_wordbag` or :func:`manyseries_to_wordbag` needs no check.
    """
    _check_words(bag, "bag")
    counts = bag.values()
    if not (set(map(type, counts)) <= {int} and min(counts, default=0) >= 0):
        bad = next(c for c in counts if type(c) is not int or c < 0)
        raise ValueError(f"bag counts must be non-negative int, got {bad!r}")
    return bag


def check_tfidf(tfidf):
    """Check the words of the model ``tfidf`` and return ``tfidf``.

    A TF*IDF model has the shape ``{"classes": [...], "vectors": {word: [one weight per
    class]}}``. Only the words (the keys of ``tfidf["vectors"]``) are checked; classes and
    weights are not. Raises ``ValueError`` (naming the first bad word) unless every word is a
    non-empty ASCII ``str`` (the built-in type: ``np.str_`` is refused). Takes a model ``dict``
    or a prepared model from :func:`prepare_tfidf`.

    The SAX-VSM functions do not check the models they are given. A model that
    :func:`bags_to_tfidf` built from checked bags needs no check.
    """
    vectors = tfidf._tfidf["vectors"] if isinstance(tfidf, _PreparedTfidf) else tfidf["vectors"]
    _check_words(vectors, "tfidf")
    return tfidf


def bags_to_tfidf(bags_dict, tf_scheme="log1p"):
    """Compute TF*IDF weight vectors for a set of word bags.

    The bags are not checked: a word must be a non-empty ASCII ``str`` and a count a
    non-negative ``int``. :func:`check_bag` checks a bag.

    ``tf_scheme`` selects the term-frequency transform (``"log1p"`` =
    ``ln(1 + tf)``, the default across Java/R/Python since sax-vsm 2.0.0;
    ``"smart"`` = ``1 + ln(tf)``, the pre-2.0.0 Java scheme). See
    :func:`_term_frequency`.
    """

    # classes
    count_size = len(bags_dict)
    classes = [*bags_dict.copy()]

    # word occurrence frequency counts
    counts = {}

    # compute frequencies
    idx = 0
    for name in classes:
        for word, count in bags_dict[name].items():
            if word in counts:
                counts[word][idx] = count
            else:
                counts[word] = [0] * count_size
                counts[word][idx] = count
        idx = idx + 1

    # compute tf*idf
    tfidf = {}  # the resulting vectors dictionary
    for word, freqs in counts.items():
        # document frequency
        df_counter = 0
        for i in freqs:
            if i > 0:
                df_counter = df_counter + 1

        # if the word is everywhere, dismiss it
        if df_counter == len(freqs):
            continue

        # tf*idf vector
        tf_idf = [0.0] * len(freqs)
        i_idx = 0
        for i in freqs:
            if i != 0:
                tf = _term_frequency(i, tf_scheme)
                idf = np.log(len(freqs) / df_counter)
                tf_idf[i_idx] = tf * idf
            i_idx = i_idx + 1

        tfidf[word] = tf_idf

    return {"vectors": tfidf, "classes": classes}


def tfidf_to_vector(tfidf, vector_label):
    """VSM implementation."""
    if isinstance(tfidf, _PreparedTfidf):
        tfidf = tfidf._tfidf
    if vector_label in tfidf["classes"]:
        idx = tfidf["classes"].index(vector_label)
        weight_vec = {}
        for word, weights in tfidf["vectors"].items():
            weight_vec[word] = weights[idx]
        return weight_vec
    else:
        # Unknown label -> empty weight vector (not a [] sentinel, which would
        # crash cosine_measure's `.keys()` access). An empty dict yields a zero
        # norm there, i.e. cosine 0 / maximal distance for an unknown class.
        return {}


def cosine_measure(weight_vec, test_bag):
    """VSM implementation.

    The words and counts are not checked; :func:`check_bag` checks a bag.

    The sums run over the words of both vectors in sorted order, so the result does not
    depend on the string-hash seed of the process (``PYTHONHASHSEED``).
    """
    sumxx, sumxy, sumyy = 0, 0, 0
    for word in sorted(set(weight_vec).union(test_bag)):
        x, y = 0, 0
        if word in weight_vec:
            x = weight_vec[word]
        if word in test_bag:
            y = test_bag[word]
        sumxx += x * x
        sumyy += y * y
        sumxy += x * y
    # Guard the norm: an empty/non-overlapping test bag or an all-zero class
    # vector (e.g. every word dismissed by idf) makes a norm zero. Treat that as
    # zero cosine -> distance 1.0 under the 1 - cosine convention, rather than
    # crashing the whole classification with ZeroDivisionError.
    denom = math.sqrt(sumxx) * math.sqrt(sumyy)
    if denom == 0:
        return 0.0
    return sumxy / denom


def cosine_distance(tfidf, test_bag):
    """Per-class cosine *distance* (``1 - cosine``) between ``test_bag`` and each
    class vector.

    A smaller value means a closer match, so :func:`class_for_bag` picks the
    class with the minimum value. Rounding in ``1 - cosine`` can give unequal cosines
    the same distance, so :func:`class_for_bag` can disagree with :func:`classify_series`.

    The class sums of ``tfidf`` are computed on every call. For repeated calls pass a model
    from :func:`prepare_tfidf`. The model and the bag are not checked. See :func:`check_tfidf`
    and :func:`check_bag`.
    """
    if isinstance(tfidf, _PreparedTfidf):
        cosines = _cosines(tfidf._tfidf, tfidf._sums, test_bag)
    else:
        cosines = _cosines(tfidf, _class_sums(tfidf), test_bag)
    return {cls: 1.0 - cosine for cls, cosine in cosines}


class _PreparedTfidf:
    """A copy of a TF*IDF model with its class sums; see :func:`prepare_tfidf`."""

    __slots__ = ("_tfidf", "_sums")

    def __init__(self, tfidf, sums):
        self._tfidf = tfidf
        self._sums = sums


def prepare_tfidf(tfidf):
    """Return a prepared model with its class sums computed once, for repeated calls.

    :func:`cosine_distance` and :func:`classify_series` compute the class sums from the whole
    model on every call. Given the prepared model in place of ``tfidf`` they do not, and
    return the same results; so do :func:`cosine_similarity`, :func:`classify_manyseries`,
    :func:`classification_accuracy`, :func:`tfidf_to_vector` and :func:`check_tfidf`.

    The returned object is for the SAX-VSM functions only: it cannot be indexed or written as
    JSON (keep the ``dict`` for saving), and a later change to ``tfidf`` does not reach it.
    Passing an already prepared model returns it unchanged.

    Raises ``ValueError`` if ``tfidf`` cannot be prepared. A model prepares when
    ``tfidf["classes"]`` is a ``list`` of labels, no two equal under ``==``, that are all
    built-in ``str``, ``int``, ``float`` or ``bool``, or all of one NumPy integer,
    floating-point or ``np.str_`` type (not ``np.bool_`` or ``np.timedelta64``), and
    ``tfidf["vectors"]`` a ``dict`` mapping built-in ``str`` words (not ``np.str_``) to
    ``list`` weight rows of one ``float`` or ``np.float64`` per class, each 0 or of magnitude
    ``1e-100`` to ``1e100``. A model built by :func:`train_tfidf` or :func:`bags_to_tfidf`
    from checked bags and such labels prepares.
    """
    if isinstance(tfidf, _PreparedTfidf):
        return tfidf
    sums = _class_sums(tfidf)
    if sums is None:
        raise ValueError(
            "tfidf cannot be prepared: expected tfidf['classes'] a list of distinct labels, "
            "all built-in str, int, float or bool or all of one NumPy integer, floating-point "
            "or np.str_ type, and tfidf['vectors'] a dict of built-in str words to lists of one "
            "float or np.float64 weight per class, each 0 or of magnitude 1e-100 to 1e100"
        )
    copy = {
        "classes": list(tfidf["classes"]),
        "vectors": {word: list(weights) for word, weights in tfidf["vectors"].items()},
    }
    return _PreparedTfidf(copy, sums)


# A weight of 0 or of magnitude 1e-100..1e100 squares to 1e-200..1e200, so no square
# underflows and no sum of squares over a vocabulary of fewer than 1e100 words overflows; an
# int64 count times such a weight does not overflow either. So the class-side sums raise no
# floating-point condition. Any other weight takes the per-class code, which raises or warns
# where it always did.
_WEIGHT_MIN, _WEIGHT_MAX = 1e-100, 1e100
_COUNT_LIMIT = 2**63  # NumPy 1.x returns a Python float for np.float64 * int beyond int64


def _plain_labels(classes):
    """Labels whose ``==`` with one another neither raises, warns nor runs user code, so looking
    them all up in ``classes`` below, before any arithmetic, changes no error or warning that
    :func:`tfidf_to_vector` would give later: built-in ``str``, ``int``, ``float`` and ``bool``,
    or labels that all have the same NumPy number or string type, timedelta excepted (two
    timedeltas of different units can raise when compared)."""
    types = {type(c) for c in classes}
    if types <= {str, int, float, bool}:
        return True
    if len(types) != 1:
        return False
    (t,) = types
    return (
        issubclass(t, (np.integer, np.floating, np.str_))
        and not issubclass(t, np.timedelta64)
        and t.__module__ == "numpy"
    )


def _distinct_plain_labels(classes):
    """Plain labels (see :func:`_plain_labels`), none equal to an earlier one:
    :func:`tfidf_to_vector` takes the weights at ``classes.index(label)``, which compares with
    ``==``, so a label equal to an earlier one would get that one's weights."""
    return _plain_labels(classes) and all(classes.index(c) == i for i, c in enumerate(classes))


def _class_sums(tfidf):
    """Per class, ``sum(x * x)`` and ``sum(x * 0)`` over the sorted vocabulary, accumulated as
    :func:`cosine_measure` does. ``sum(x * 0)`` is always zero; it carries the type (``int``,
    ``float`` or ``np.float64``) that ``sum(x * y)`` has there.

    Returns ``None``, meaning use the per-class code, unless ``vectors`` is a ``dict`` of
    ``str`` words, ``classes`` a ``list`` of plain labels that :func:`tfidf_to_vector` finds at
    their own positions, and every weight list a ``list`` of one ``float`` or ``np.float64`` per
    class, 0 or of magnitude ``_WEIGHT_MIN``..``_WEIGHT_MAX``.
    """
    try:
        classes, vectors = tfidf["classes"], tfidf["vectors"]
        if type(classes) is not list or type(vectors) is not dict:
            return None
        n = len(classes)
        if not _distinct_plain_labels(classes):
            return None
        if not all(type(w) is str for w in vectors):
            return None
    except (KeyError, TypeError):
        return None
    sq_sums, zero_sums = [0] * n, [0] * n
    for word in sorted(vectors):
        weights = vectors[word]
        if type(weights) is not list or len(weights) != n:
            return None
        for i, x in enumerate(weights):
            if type(x) not in (float, np.float64) or not (
                x == 0 or _WEIGHT_MIN <= abs(x) <= _WEIGHT_MAX
            ):
                return None
            sq_sums[i] += x * x
            zero_sums[i] += x * 0
    return sq_sums, zero_sums


def _trusted_class_sums(tfidf):
    """Like :func:`_class_sums`, skipping the per-word and per-weight gates for a model
    just built by :func:`bags_to_tfidf` from saxpy's own word bags."""
    classes, vectors = tfidf["classes"], tfidf["vectors"]
    n = len(classes)
    if not _distinct_plain_labels(classes):
        return None
    sq_sums, zero_sums = [0] * n, [0] * n
    for word in sorted(vectors):
        for i, x in enumerate(vectors[word]):
            sq_sums[i] += x * x
            zero_sums[i] += x * 0
    return sq_sums, zero_sums


def _plain_bag(test_bag):
    return type(test_bag) is dict and all(
        type(w) is str and type(c) is int and -_COUNT_LIMIT < c < _COUNT_LIMIT
        for w, c in test_bag.items()
    )


def _cosines(tfidf, sums, test_bag):
    """Yield (class, cosine) pairs, given ``sums = _class_sums(tfidf)``.

    A class word outside ``test_bag`` adds an exact zero to ``sum(x * y)``, and a bag word
    outside the vocabulary adds the int 0 to the class sums, so only the bag's words, in sorted
    order, are summed here; the class norms come from ``sums``. Uses the per-class code when
    ``sums`` is ``None`` or the bag is not a ``dict`` of ``str`` to ``int`` counts within int64.
    """
    classes = tfidf["classes"]
    if sums is None or not _plain_bag(test_bag):
        for cls in classes:
            yield cls, cosine_measure(tfidf_to_vector(tfidf, cls), test_bag)
        return
    sq_sums, zero_sums = sums
    vectors = tfidf["vectors"]
    sumyy = 0
    cross = list(zero_sums)
    for word in sorted(test_bag):
        y = test_bag[word]
        sumyy += y * y
        weights = vectors.get(word)
        if weights is not None:
            for i, x in enumerate(weights):
                cross[i] += x * y
    norm = math.sqrt(sumyy)
    for cls, sq, xy in zip(classes, sq_sums, cross, strict=True):
        denom = math.sqrt(sq) * norm
        yield cls, 0.0 if denom == 0 else xy / denom


def cosine_similarity(tfidf, test_bag):
    """Deprecated alias for :func:`cosine_distance`.

    Despite the name this returns cosine *distance* (``1 - cosine``), not
    similarity. The function was published under this misleading name; it is
    kept as an alias for backward compatibility and may be removed in a future
    release. Prefer :func:`cosine_distance`.
    """
    return cosine_distance(tfidf, test_bag)


def class_for_bag(distance_dict):
    """Return the label with the smallest distance (the best match).

    ``distance_dict`` is the per-class mapping from :func:`cosine_distance`. Among labels at
    the same smallest distance, returns the first in the mapping's order. Raises ``ValueError``
    if ``distance_dict`` is empty.
    """
    return min(distance_dict, key=lambda x: distance_dict[x])


# ---------------------------------------------------------------------------
# Convenience classifier layer (train / classify) + UCR data loader.
#
# These compose the building blocks above into a runnable SAX-VSM classifier,
# matching the Java sax-vsm_classic (SAXVSMClassifier) and jmotif-R README
# walkthroughs. The pipeline is: per-class word bags -> TF*IDF class vectors;
# classify a new series by the largest cosine similarity.
# ---------------------------------------------------------------------------


def load_ucr_data(path):
    """Load a UCR/jMotif text dataset into ``{label: [np.ndarray, ...]}``.

    The format (shared by the jMotif Java/R demos) is one series per line:
    a class label in column 0, then the series values, whitespace- or
    comma-separated. An empty or whitespace-only field between commas is a NaN
    sample. The last trailing comma is a delimiter, so four trailing commas
    add three NaNs. Lines of only commas or whitespace are skipped. A row
    with samples but no label raises ``ValueError`` naming the line.

    Labels are returned as strings, as written, with one exception: a
    label that is a whole number in decimal notation (``1``, ``01``, ``+1``, ``1.0``,
    ``1.0000000e+000``) becomes its digits, ``"1"``. The test is exact, with no rounding
    through float, so ``10000000000000001`` and ``10000000000000000`` stay two classes;
    ``1.5`` and ``1.50`` stay as written. A label that is not a number (``"walk"``) is kept
    as written. A label that is infinite or NaN in any spelling (``inf``, ``-Infinity``,
    ``nan``, ``NaN``, ``sNaN``) raises ``ValueError`` naming the line (from 1), and so does
    a series value that is not a number. Whole numbers of more than 4300 digits, Python's
    limit for converting an int to text, are kept as written. jMotif Java truncates a numeric
    label to an integer (``1.5`` reads as ``1``); saxpy does not.
    """
    data = {}
    with open(path) as fh:
        for row, line in enumerate(fh, start=1):
            fields = line.split(",")
            if not fields[0].strip():
                if any(field.strip() for field in fields[1:]):
                    raise ValueError(f"{path}: line {row}: the label is empty")
                continue
            # Only interior fields can be missing samples. A final comma ends the row.
            for i in range(1, len(fields) - 1):
                if not fields[i].strip():
                    fields[i] = "nan"
            parts = " ".join(fields).split()
            label = parts[0]
            try:
                number = Decimal(label)
            except InvalidOperation:
                number = None
            if number is not None:
                if not number.is_finite():
                    raise ValueError(f"{path}: line {row}: the label {label!r} is not finite")
                # a whole number of at most 4300 digits (Python's int-to-str limit)
                if number == number.to_integral_value() and number.adjusted() < 4300:
                    label = str(int(number))
            try:
                values = np.array([float(x) for x in parts[1:]])
            except ValueError as e:
                raise ValueError(f"{path}: line {row}: {e}") from None
            data.setdefault(label, []).append(values)
    return data


def train_tfidf(
    labeled_data,
    win_size,
    paa_size,
    alphabet_size=3,
    nr_strategy="exact",
    znorm_threshold=0.01,
    tf_scheme="log1p",
):
    """Train SAX-VSM class vectors from labeled training series.

    ``labeled_data`` maps each class label to a sequence of training series
    (as returned by :func:`load_ucr_data`); the series may differ in length, but one
    shorter than ``win_size`` raises ``ValueError``. Each class becomes one merged word
    bag (:func:`manyseries_to_wordbag`); the bags are then TF*IDF-weighted
    (:func:`bags_to_tfidf`). Returns the tfidf structure ready for
    :func:`classify_series`.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``.
    """
    _check_znorm_threshold(znorm_threshold)
    labeled_data = {label: _impute_each(sl) for label, sl in labeled_data.items()}
    bags = {
        label: manyseries_to_wordbag(
            series_list,
            win_size,
            paa_size,
            alphabet_size,
            nr_strategy,
            znorm_threshold,
        )
        for label, series_list in labeled_data.items()
    }
    return bags_to_tfidf(bags, tf_scheme=tf_scheme)


def classify_series(
    series,
    tfidf,
    win_size,
    paa_size,
    alphabet_size=3,
    nr_strategy="exact",
    znorm_threshold=0.01,
):
    """Predict the class label of one series against trained TF*IDF vectors.

    The series is converted to a word bag (same SAX transform as training) and
    assigned to the class with the largest cosine similarity. If every class
    ties (e.g. a non-overlapping bag yields an all-zero similarity vector) the
    result is ambiguous and ``None`` is returned -- mirroring the Java
    classifier, which counts an all-equal result as a (forced) misclassification
    rather than letting dict order pick a winner.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``. The class sums of ``tfidf`` are computed on every call; for
    repeated calls pass a model from :func:`prepare_tfidf`. The model is not checked; see
    :func:`check_tfidf`.
    """
    return _classify_series(
        series, tfidf, {}, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold
    )


def _classify_series(
    series, tfidf, cache, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold
):
    """:func:`classify_series`, keeping the class sums of ``tfidf`` in ``cache`` across calls.

    They are computed after the word bag, so an error in the series is raised before one in
    ``tfidf``.
    """
    _check_znorm_threshold(znorm_threshold)
    series = _impute(series)
    test_bag = series_to_wordbag(
        series, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold
    )
    if isinstance(tfidf, _PreparedTfidf):
        cosines = _cosines(tfidf._tfidf, tfidf._sums, test_bag)
    else:
        if "sums" not in cache:
            cache["sums"] = _class_sums(tfidf)
        cosines = _cosines(tfidf, cache["sums"], test_bag)
    scores = dict(cosines)
    if len(set(scores.values())) <= 1:
        return None
    return max(scores, key=scores.__getitem__)


def _classify_manyseries(
    series_list, tfidf, cache, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold
):
    return [
        _classify_series(
            series, tfidf, cache, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold
        )
        for series in series_list
    ]


def classify_manyseries(
    series_list,
    tfidf,
    win_size,
    paa_size,
    alphabet_size=3,
    nr_strategy="exact",
    znorm_threshold=0.01,
):
    """Predict the class label of each series in ``series_list``, in order.

    ``series_list`` is a list of series or a 2-D array, one series per row. Returns a
    ``list`` of predicted labels, with ``None`` where every class ties; the result equals
    ``[classify_series(s, tfidf, ...) for s in series_list]``.

    The class sums of ``tfidf`` are computed once per call, so ``tfidf`` must not change
    during the call. Also accepts a prepared model from :func:`prepare_tfidf`. The model is
    not checked; see :func:`check_tfidf`.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf`` raises
    ``ValueError``. It is checked before the first series.
    """
    _check_znorm_threshold(znorm_threshold)
    return _classify_manyseries(
        series_list, tfidf, {}, win_size, paa_size, alphabet_size, nr_strategy, znorm_threshold
    )


def classification_accuracy(
    test_data,
    tfidf,
    win_size,
    paa_size,
    alphabet_size=3,
    nr_strategy="exact",
    znorm_threshold=0.01,
):
    """Fraction of ``test_data`` series classified correctly.

    ``test_data`` is a ``{label: [series, ...]}`` mapping like the training
    data. Each series is classified with :func:`classify_series`; an ambiguous
    (``None``) prediction counts as incorrect. To get the predicted labels
    themselves, use :func:`classify_manyseries`. The class sums of ``tfidf`` are
    computed once for all series, so ``tfidf`` must not change during the call.

    ``znorm_threshold`` must be finite and > 0; 0, a negative value, NaN or ``inf``
    raises ``ValueError``.
    """
    _check_znorm_threshold(znorm_threshold)
    test_data = {label: _impute_each(sl) for label, sl in test_data.items()}
    correct = 0
    total = 0
    cache = {}
    for true_label, series_list in test_data.items():
        preds = _classify_manyseries(
            (np.atleast_1d(np.squeeze(np.asarray(series))) for series in series_list),
            tfidf,
            cache,
            win_size,
            paa_size,
            alphabet_size,
            nr_strategy,
            znorm_threshold,
        )
        correct += sum(1 for predicted in preds if predicted == true_label)
        total += len(preds)
    return correct / total if total else 0.0
