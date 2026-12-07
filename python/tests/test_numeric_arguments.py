"""The port's answer to each call of oracle/probes/numeric-arguments.R, against susieR's.

Each line of oracle/probes/results/numeric-arguments.txt is a call and what susieR did with it:
its error, or "no error" with a fit's PIP sum to six digits. The test makes the same call on the
same data and expects the same line. The file is the macOS arm64 oracle's; on x86_64 Linux the
test expects the Linux oracle's line where the two differ.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import math
import re
import sys
import tracemalloc
import warnings

import numpy as np
import pytest
from conftest import REPO, needs_fits

import susie_rs as sr

RESULTS = REPO / "oracle" / "probes" / "results" / "numeric-arguments.txt"

# The probe's data, which has no random draw.
_k = np.arange(500)
X = np.reshape(((_k * 37 + 11) % 101) / 101 - 0.5, (50, 10), order="F")
X[:, 1] = X[:, 0] + 1e-3 * X[:, 2]
y = X[:, 0] + 0.5 * X[:, 4] * X[:, 5]
y2 = X[:, 0] + 0.3 * X[:, 6]
n = 50
Xc = X - X.mean(axis=0)
XtX = Xc.T @ Xc
Xty = Xc.T @ (y - y.mean())
yty = float((y - y.mean()) @ (y - y.mean()))
R = np.corrcoef(X, rowvar=False)
z = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(10)]) * np.sqrt(n)
_SS = {"XtX": XtX, "Xty": Xty, "yty": yty, "n": n, "L": 2}
_RSS = {"z": z, "R": R, "n": n, "L": 2}
_NIG = {"estimate_residual_method": "NIG"}


@functools.cache
def _fits():
    fit = sr.susie(X, y, L=2)
    fit2 = sr.susie(X, y2, L=2)
    return fit, fit2, sr.susie_post_outcome_configuration([fit, fit2])


def _init(**fields):
    """The fit of the probe's data, with ``fields`` replaced, as R's ``init[name] <- list(value)``
    replaces them."""
    fields = {
        name: np.asarray(value) if isinstance(value, list) else value
        for name, value in fields.items()
    }
    return dataclasses.replace(_fits()[0], **fields)


# Each entry of the probe: its call, with the probed arguments as a dictionary.
_ENTRIES = {
    "susie": lambda a: sr.susie(**{"X": X, "y": y, "L": 2, **a}),
    "susie_ss": lambda a: sr.susie_ss(**{**_SS, **a}),
    "susie_rss": lambda a: sr.susie_rss(**{**_RSS, **a}),
    "susie_rss, one panel": lambda a: sr.susie_rss(**{**_RSS, "R": [R], **a}),
    "susie_rss, two panels": lambda a: sr.susie_rss(**{**_RSS, "R": [R, R], **a}),
    "susie_rss_lambda": lambda a: sr.susie_rss_lambda(**{**_RSS, "lambda_": 0.1, **a}),
    "susie_trendfilter": lambda a: sr.susie_trendfilter(**{"y": y, "order": 0, "L": 2, **a}),
    "susie_auto": lambda a: sr.susie_auto(**{"X": X, "y": y, **a}),
    "susie_ss, NIG": lambda a: sr.susie_ss(**{**_SS, **_NIG, **a}),
    "susie_rss, NIG": lambda a: sr.susie_rss(**{**_RSS, **_NIG, **a}),
    "susie_rss, no n": lambda a: sr.susie_rss(**{"z": z, "R": R, "L": 2, **a}),
    "susie_rss, bhat": lambda a: sr.susie_rss(
        **{"bhat": z / 10, "shat": np.full(10, 0.1), "R": R, "n": n, "L": 2, **a}
    ),
    "susie_rss, X": lambda a: sr.susie_rss(**{"z": z, "X": X, "n": n, "L": 2, **a}),
    "susie_rss_lambda, X": lambda a: sr.susie_rss_lambda(
        **{"z": z, "X": X, "n": n, "L": 2, "lambda_": 0.1, **a}
    ),
    "susie_rss, control": lambda a: sr.susie_rss(**_RSS, control=sr.susie_rss_control(**a)),
    # R's control may be any list; the Python package's is an RssControl.
    "susie_rss, control list": lambda a: sr.susie_rss(**_RSS, control=sr.RssControl(**a)),
    "susie_get_cs": lambda a: sr.susie_get_cs(**{"fit": _fits()[0], "X": X, **a}),
    "susie, model_init": lambda a: sr.susie(X, y, L=2, model_init=_init(**a)),
    "susie_post_outcome_configuration": lambda a: sr.susie_post_outcome_configuration(
        list(_fits()[:2]), **a
    ),
    "summary.susie_post_outcome_configuration": lambda a: _fits()[2].summary(**a),
    "slot_prior_betabinom": lambda a: sr.slot_prior_betabinom(**a),
    "slot_prior_poisson": lambda a: sr.slot_prior_poisson(**{"C": 2, **a}),
    "slot_prior_poisson, C": lambda a: sr.slot_prior_poisson(**a),
}

# The Python spelling of an argument R names differently.
_PYTHON_NAME = {"lambda": "lambda_"}

# The calls where the port departs from susieR, with the port's outcome
# (docs/susier-divergences.md records each).
_N_REFUSED = (
    "NotImplementedError: an n that is not one number or logical (susieR compares a string with "
    "1 as a string, or fails by accident) is not supported"
)
_Z_REFUSED = (
    "NotImplementedError: a z of strings with an n above 1 (susieR's PVE adjustment fails by "
    "accident) is not supported"
)
_DEPARTURES: dict[tuple[str, str], str] = {
    # An n that is not one number or logical, where susieR compares a string with 1 as a string
    # ("0.5" <= 1 holds, so a later check stops with susieR's message) or fails by accident.
    # The port refuses it where R first compares it: in susie_rss's PVE adjustment, before the
    # multi-panel check.
    **{
        (entry, f"n = {value}"): _N_REFUSED
        for entry in ("susie_ss", "susie_ss, NIG")
        for value in ('"0.5"', "c(0.5, 0.5)", "NULL", '"50"', "numeric(0)")
    },
    **{
        (entry, f"n = {value}"): _N_REFUSED
        for entry in ("susie_rss", "susie_rss, one panel", "susie_rss, two panels")
        for value in ('"0.5"', "c(0.5, 0.5)", '"50"', "numeric(0)")
    },
    ("susie_rss, two panels", 'n = "0.5" & null_weight = TRUE'): _N_REFUSED,
    ("susie_rss", 'n = "50" & R_finite = "0.5"'): _N_REFUSED,
    # A z of strings that the Wald PVE adjustment would compute with, where susieR fails by
    # accident.
    **{("susie_rss", f"z = {value}"): _Z_REFUSED for value in ('"0.5"', 'rep("0.5", 10)')},
    # susie_rss_lambda reads z as numbers and refuses a string, where susieR stops by accident.
    **{
        ("susie_rss_lambda", f"z = {value}"): (
            "TypeError: z must hold real numbers of at most 64 bits, got <U3"
        )
        for value in ('"0.5"', 'rep("0.5", 10)')
    },
    ("susie_rss_lambda", "z = NULL"): "error: z is required (not an R stop)",
    # susie_rss_lambda computes residual_variance - lambda first, and stops by accident on a
    # string there.
    ("susie_rss_lambda", 'residual_variance = "0.5"'): (
        "TypeError: residual_variance must hold real numbers of at most 64 bits, got <U3"
    ),
    # An integer matrix fails is.double(), where the package reads one as doubles, as it reads
    # any numpy integer or float32 array.
    ("susie", "X = (X > 0) + 0L"): "no error, pip sum 1",
    ("susie_ss", "XtX = (XtX > 0) + 0L"): (
        "error: est_residual_variance() failed: the estimated value is negative"
    ),
    ("susie_rss_lambda", "R = (abs(R) > 0.5) + 0L"): (
        "error: The correlation matrix (10 by 10) is not a positive semidefinite matrix. The "
        'smallest eigenvalue is -0.675130870566646. You can bypass this by "check_R = FALSE" '
        "which instead sets negative eigenvalues to 0 to allow for continued computations."
    ),
    # susieR keeps the names of a named null_weight or prior_variance on pi or V, which the port
    # does not carry, so it refuses one.
    **{
        (entry, "null_weight = c(a = 0.5)"): (
            "NotImplementedError: a named null_weight is not supported: susieR may carry its "
            "names into the fit"
        )
        for entry in (
            "susie",
            "susie_ss",
            "susie_rss",
            "susie_rss, one panel",
            "susie_rss, two panels",
            "susie_rss_lambda",
            "susie_trendfilter",
            "susie_auto",
        )
    },
    ("susie_rss_lambda", "prior_variance = c(a = 0.5)"): (
        "NotImplementedError: a named prior_variance is not supported: susieR may carry its "
        "names into the fit"
    ),
    # A matrix of strings where susieR computes with it, and fails by accident.
    **{
        key: (
            "NotImplementedError: an R or X of strings (susieR fails on it by accident once it "
            "computes with it) is not supported"
        )
        for key in (
            ("susie_rss", "R = matrix(as.character(R), 10)"),
            ("susie_rss", "R = matrix(as.character(R), 10) & maf = rep(0.3, 10)"),
            ("susie_rss_lambda", 'R = replace(matrix(as.character(R), 10), 2, "0")'),
            ("susie_rss_lambda, X", "X = matrix(as.character(X), 50)"),
        )
    },
    # nrow() or ncol() of a vector is NULL, which susieR's dimension checks fail on by accident.
    **{
        (entry, f"{name} = {name}[, 1]"): (
            f"NotImplementedError: an {name} that is not 2-D (susieR fails on it by accident) "
            "is not supported"
        )
        for entry, name in (
            ("susie_rss", "R"),
            ("susie_rss_lambda", "R"),
            ("susie_rss_lambda, X", "X"),
        )
    },
    # None is a model_init field left out, which susieR's NULL field fails on by accident.
    ("susie, model_init", "V = NULL"): "no error, pip sum 2",
    ("susie, model_init", "sigma2 = NULL"): "no error, pip sum 2",
    # if (sigma2 < 0) fails by accident on any length but one.
    **{
        ("susie, model_init", f"sigma2 = {value}"): (
            "NotImplementedError: a model_init$sigma2 that is not one value (susieR's "
            "if (sigma2 < 0) fails by accident) is not supported"
        )
        for value in ("c(0.5, 0.5)", "numeric(0)")
    },
    # The mixture constructor computes sqrt(n - 1) * z, which fails by accident on strings.
    **{
        (entry, 'z = rep("0.5", 10) & z_method = "score"'): (
            "NotImplementedError: a z of strings with a list of panels (susieR's mixture "
            "constructor fails by accident) is not supported"
        )
        for entry in ("susie_rss, one panel", "susie_rss, two panels")
    },
}

# The x86_64 Linux oracle's line for each call where it differs from the macOS results
# (oracle/run.sh oracle/probes/numeric-arguments.R). Every other line but the platform line is
# the same.
_LINUX_LINES: dict[tuple[str, str], str] = {
    ("susie_rss_lambda", "R = replace(abs(R) > 0.5, 2, !(abs(R)[2] > 0.5))"): (
        "error: The correlation matrix (10 by 10) is not a positive semidefinite matrix. The "
        'smallest eigenvalue is -0.744644285905035. You can bypass this by "check_R = FALSE" '
        "which instead sets negative eigenvalues to 0 to allow for continued computations."
    ),
}

# The values the probe gives as R source that is not a literal. An R integer matrix is a numpy
# integer array, a missing double a masked float, and a named double a Named.
_R_LOGICAL = abs(R) > 0.5


def _flipped(matrix):
    """``replace(matrix, 2, !matrix[2])``: R's second element, row 2 of column 1, negated."""
    matrix = matrix.copy()
    matrix[1, 0] = not matrix[1, 0]
    return matrix


def _strings(matrix):
    """``matrix(as.character(m), nrow(m))``, R's strings of a double matrix. A square one is
    symmetric, as R's ``cor()`` and ``crossprod()`` make it and numpy's need not."""
    if matrix.shape[0] == matrix.shape[1]:
        matrix = np.tril(matrix) + np.tril(matrix, -1).T
    return np.vectorize(lambda v: repr(float(v)))(matrix)


def _strings_with_zero(matrix):
    """``replace(matrix(as.character(m), nrow(m)), 2, "0")``."""
    strings = _strings(matrix)
    strings[1, 0] = "0"
    return strings


def _masked_pair(matrix):
    """``replace(matrix, c(2, 11), NA)``: row 2 of column 1 and row 1 of column 2 missing."""
    mask = np.zeros(matrix.shape, dtype=bool)
    mask[1, 0] = mask[0, 1] = True
    return np.ma.masked_array(matrix, mask=mask)


_SOURCE = {
    "R": lambda: R,
    "X > 0": lambda: X > 0,
    "(X > 0) + 0L": lambda: (X > 0).astype(np.int32),
    "XtX > 0": lambda: XtX > 0,
    "(XtX > 0) + 0L": lambda: (XtX > 0).astype(np.int32),
    "abs(R) > 0.5": lambda: _R_LOGICAL,
    "(abs(R) > 0.5) + 0L": lambda: _R_LOGICAL.astype(np.int32),
    "list(abs(R) > 0.5)": lambda: [_R_LOGICAL],
    "list((abs(R) > 0.5) + 0L)": lambda: [_R_LOGICAL.astype(np.int32)],
    "list(R, abs(R) > 0.5)": lambda: [R, _R_LOGICAL],
    "list(R, (abs(R) > 0.5) + 0L)": lambda: [R, _R_LOGICAL.astype(np.int32)],
    "list(R, R[, -1])": lambda: [R, R[:, 1:]],
    "replace(XtX > 0, 2, !(XtX[2] > 0))": lambda: _flipped(XtX > 0),
    "replace(abs(R) > 0.5, 2, !(abs(R)[2] > 0.5))": lambda: _flipped(_R_LOGICAL),
    "matrix(as.character(X), 50)": lambda: _strings(X),
    "matrix(as.character(X[, -1]), 50)": lambda: _strings(X[:, 1:]),
    "replace(abs(R) > 0.5, c(2, 11), NA)": lambda: _masked_pair(_R_LOGICAL),
    "matrix(as.character(XtX), 10)": lambda: _strings(XtX),
    "matrix(as.character(R), 10)": lambda: _strings(R),
    'replace(matrix(as.character(R), 10), 2, "0")': lambda: _strings_with_zero(R),
    "list(matrix(as.character(R), 10))": lambda: [_strings(R)],
    "list(R, matrix(as.character(R), 10))": lambda: [R, _strings(R)],
    "X[, 1]": lambda: X[:, 0],
    "R[, 1]": lambda: R[:, 0],
    "list(R, R[, 1])": lambda: [R, R[:, 0]],
    "NA_real_": lambda: np.ma.masked_array([0.0], mask=[True]),
    "numeric(0)": lambda: np.array([], dtype=np.float64),
    "c(a = 0.5)": lambda: sr.Named(np.array([0.5]), names=["a"]),
    "list(r_tol = TRUE)": lambda: sr.RssControl(r_tol=True),
    # susie_rss() forces its control argument first; Python evaluates it before the call.
    "susie_rss_control(r_tol = TRUE)": lambda: sr.susie_rss_control(r_tol=True),
}


def _python_value(source: str):
    """The Python value of the R source the probe prints: a vector is a list."""
    if source in _SOURCE:
        return _SOURCE[source]()
    text = re.sub(r"\bTRUE\b", "True", source)
    text = re.sub(r"\bFALSE\b", "False", text)
    text = re.sub(r"\bNULL\b", "None", text)
    rep = re.fullmatch(r"rep\((.*), (\d+)\)", text)
    if rep:
        return [ast.literal_eval(rep[1])] * int(rep[2])
    if text.startswith("c("):
        return list(ast.literal_eval("[" + text[2:-1] + "]"))
    return ast.literal_eval(text)


def _probe_lines():
    """(entry, arguments, susieR's outcome) for each call that gives arguments, where arguments
    is the probe's text: one or two ``name = value``, joined by `` & ``."""
    labels = sorted(_ENTRIES, key=len, reverse=True)
    cases = []
    for line in RESULTS.read_text().splitlines()[1:]:
        if line.startswith("names of "):
            continue
        base = next((label for label in labels if line.startswith(label + ": ")), None)
        if base is not None:
            cases.append((base, "", line[len(base) + 2 :]))
            continue
        entry = next(label for label in labels if line.startswith(label + ", "))
        match = re.fullmatch(r"(.*?): (no error.*|error: .*)", line[len(entry) + 2 :])
        cases.append((entry, match[1], match[2]))
    return cases


def _arguments(text: str) -> dict:
    pairs = (arg.split(" = ", 1) for arg in text.split(" & ") if arg)
    return {_PYTHON_NAME.get(name, name): _python_value(value) for name, value in pairs}


def _outcome(entry: str, arguments) -> str:
    """What the call gives, with ``arguments()`` made inside it, as R forces a promise."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _ENTRIES[entry](arguments())
    except ValueError as error:
        # The package marks the errors that are susieR's stops.
        marked = "" if getattr(error, "r_stop", False) else " (not an R stop)"
        return f"error: {error}{marked}"
    except Exception as error:  # noqa: BLE001 - any other type is a mismatch the assert shows
        return f"{type(error).__name__}: {error}"
    if isinstance(result, sr.SusieFit):
        return f"no error, pip sum {float(np.sum(result.pip)):.6g}"
    return "no error"


def _same(got: str, want: str) -> bool:
    """Whether two outcomes agree. The PIP sums come from the macOS oracle to six digits, so they
    are compared to a relative 1e-5, which a last-digit difference on another platform passes."""
    prefix = "no error, pip sum "
    if got.startswith(prefix) and want.startswith(prefix):
        return math.isclose(float(got[len(prefix) :]), float(want[len(prefix) :]), rel_tol=1e-5)
    return got == want


def _numpy_forms(value):
    """The numpy spellings of a logical value, which must give what the Python value gives."""
    if isinstance(value, bool):
        return [np.bool_(value), np.array(value), np.array([value])]
    if isinstance(value, list) and value and all(isinstance(v, bool) for v in value):
        return [np.array(value)]
    return []


_CASES = _probe_lines()


@needs_fits
@pytest.mark.parametrize(
    ("entry", "arguments", "expected"), _CASES, ids=[f"{e}, {a}" if a else e for e, a, _ in _CASES]
)
def test_argument_stops_as_susier_does(entry, arguments, expected):
    if sys.platform != "darwin":
        expected = _LINUX_LINES.get((entry, arguments), expected)
    if (entry, arguments) in _DEPARTURES:
        got = _outcome(entry, lambda: _arguments(arguments))
        assert _same(got, _DEPARTURES[entry, arguments]), got
        return
    got = _outcome(entry, lambda: _arguments(arguments))
    assert _same(got, expected), got
    if arguments and " & " not in arguments:
        name, source = arguments.split(" = ", 1)
        for form in _numpy_forms(_python_value(source)):
            arg = {_PYTHON_NAME.get(name, name): form}
            got = _outcome(entry, lambda arg=arg: arg)
            assert _same(got, expected), (repr(form), got)


def test_probe_covers_every_entry():
    assert {entry for entry, *_ in _CASES} == set(_ENTRIES)


def test_linux_lines_name_probe_calls_outside_the_departures():
    # The departure branch never reads the Linux line, so a key there would go unchecked.
    calls = {(entry, arguments) for entry, arguments, _ in _CASES}
    assert set(_LINUX_LINES) <= calls - set(_DEPARTURES)


def _names_lines():
    """Each option of the probe's names lines, and whether susieR dropped its names everywhere."""
    lines = [line for line in RESULTS.read_text().splitlines() if line.startswith("names of ")]
    return {line[len("names of ") :].split(": ", 1)[0]: ": dropped in " in line for line in lines}


def test_names_are_dropped_only_where_susier_drops_them():
    dropped = _names_lines()
    assert dropped, "the probe has no names lines"
    assert {name for name, gone in dropped.items() if gone} == set(sr._fit._NAMES_DROPPED)


@needs_fits
@pytest.mark.parametrize("name", sorted(name for name, gone in _names_lines().items() if not gone))
def test_a_name_susier_keeps_is_refused(name):
    value = sr.Named(np.array([{"prior_variance": 50.0}.get(name, 0.5)]), names=["a"])
    entry = "susie_rss_lambda" if name == "prior_variance" else "susie"
    with pytest.raises(NotImplementedError, match=f"a named {name} is not supported"):
        _ENTRIES[entry]({name: value})


@needs_fits
@pytest.mark.parametrize(
    ("name", "value", "extra"),
    [
        ("maf", np.full(10, 0.3), {}),
        ("prior_variance_grid", np.array([0.1, 1.0]), {}),
        ("mixture_weights", np.array([0.3, 0.7]), {"prior_variance_grid": [0.1, 1.0]}),
    ],
)
def test_a_name_susier_drops_is_dropped(name, value, extra):
    named = sr.Named(value, names=[f"a{i}" for i in range(len(value))])
    plain = sr.susie_rss(z, R, n=n, L=2, **extra, **{name: value})
    fit = sr.susie_rss(z, R, n=n, L=2, **extra, **{name: named})
    np.testing.assert_array_equal(fit.pip, plain.pip)


class _LargeSparse:
    """A sparse matrix by its attributes, 200,000 square, with no data."""

    shape = (200_000, 200_000)
    ndim = 2
    indptr = np.zeros(200_001, dtype=np.int64)
    indices = np.zeros(0, dtype=np.int32)
    data = np.zeros(0)
    format = "csc"


@needs_fits
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"R": [R, _LargeSparse()]}, "Each element of R list must be a numeric matrix."),
        ({"R": [_LargeSparse(), R]}, "Each element of R list must be a numeric matrix."),
        ({"X": _LargeSparse()}, "X must be a numeric matrix."),
    ],
)
def test_sparse_panel_or_x_stops_without_allocating_its_shape(arguments, message):
    # The core stops on a placeholder, which must not take the matrix's size. numpy reports its
    # buffers to tracemalloc, a lazily committed one included.
    call = {"z": z, "R": None if "X" in arguments else R, "n": n, **arguments}
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=re.escape(message)) as error:
            sr.susie_rss(**call)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert error.value.r_stop
    assert peak < 2**30, peak


_P = 1000
_LOGICAL = np.asfortranarray(np.eye(_P, dtype=bool))
_LARGE_Z = np.zeros(_P)
_EYE = np.eye(_P, order="F")


@needs_fits
@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: sr.susie(_LOGICAL, np.zeros(_P)), "Input X must be a double-precision matrix"),
        (
            lambda: sr.susie_ss(_LOGICAL, _LARGE_Z, 1.0, 50, L=2),
            "XtX must be a numeric dense or sparse matrix.",
        ),
        (lambda: sr.susie_rss(_LARGE_Z, X=_LOGICAL, n=50), "X must be a numeric matrix."),
        (
            lambda: sr.susie_rss(_LARGE_Z, [_EYE, _LOGICAL], n=50),
            "Each element of R list must be a numeric matrix.",
        ),
    ],
    ids=["susie X", "XtX", "susie_rss X", "panel"],
)
def test_logical_matrix_stops_without_a_float_copy(call, message):
    # A float64 copy of the matrix would take 8 MB.
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=re.escape(message)) as error:
            call()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert error.value.r_stop
    assert peak < _P * _P * 4, peak


@needs_fits
def test_masked_logical_matrix_is_logical():
    # R's logical matrix with an NA is still logical, so is.double() stops on it.
    masked = np.ma.masked_array(X > 0, mask=np.zeros(X.shape, dtype=bool))
    masked.mask[0, 0] = True
    with pytest.raises(ValueError, match="Input X must be a double-precision matrix") as error:
        sr.susie(masked, y, L=2)
    assert error.value.r_stop
    # Without n, susie_rss() passes R to sufficient_stats_constructor() as XtX.
    masked = np.ma.masked_array(_R_LOGICAL, mask=np.zeros((10, 10), dtype=bool))
    masked.mask[0, 1] = masked.mask[1, 0] = True
    with pytest.raises(ValueError, match="XtX must be a numeric dense or sparse matrix.") as error:
        sr.susie_rss(z, masked, L=2)
    assert error.value.r_stop
