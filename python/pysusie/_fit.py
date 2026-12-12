"""``susie``, ``susie_ss``, ``susie_rss``, ``susie_rss_lambda``, ``susie_ser``, ``susie_auto``,
``susie_trendfilter``, ``susie_init_coef``, ``susie_rss_control`` and ``fit_loci`` over the Rust
core.

This layer moves data and never computes with it: every reduction and every arithmetic step is
in Rust, in R's operation order. Arrays are passed to the core as they are when their memory
already holds a column-major float64 matrix, and copied once otherwise.

A fit reads its arrays in place with the interpreter lock released. Another thread must not
write to an array while a fit is reading it.
"""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, cast, overload

import numpy as np

from . import _codec, _core, _types
from ._ibss import PreparedSusie, _prepared
from ._ld import LD, _ld, _partial_row_names
from ._marshal import (
    _NAMES_DROPPED,
    MatPayload,
    _bare,
    _control,
    _control_options,
    _count,
    _diagnostic,
    _error,
    _floats,
    _local,
    _matrix,
    _optional_vector,
    _outcome,
    _raw,
    _raw_sink,
    _real,
    _summary_stat,
    _threads,
    _unwrap,
    _vector,
    _whole,
    _x,
    last_handled,
)
from ._types import Named, ReferenceSize, RssControl, SlotPrior, SusieFit, SusieInit
from ._warnings import emit

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from ._fit_options import IndividualOptions, RssLambdaOptions, RssOptions, SuffStatOptions

_FitArgs = ParamSpec("_FitArgs")
_LOCI_FITS: dict[Callable[..., SusieFit | PreparedSusie], Callable[..., Mapping[str, Any]]] = {}

# Pickles written before the type split resolve these names through this module.
CredibleSets = _types.CredibleSets
Eigen = _types.Eigen
Kriging = _types.Kriging
PosteriorSamples = _types.PosteriorSamples
SusieInternalError = _types.SusieInternalError

__all__ = [
    "fit_loci",
    "last_handled",
    "susie",
    "susie_auto",
    "susie_init_coef",
    "susie_rss",
    "susie_rss_control",
    "susie_rss_lambda",
    "susie_ser",
    "susie_ss",
    "susie_trendfilter",
]

# Re-exported for internal/test callers that inspect _fit directly.
_ = (_NAMES_DROPPED, _raw, _real, last_handled)

# The options each fit's dictionary carries, under R's names, from the core's readers.
_OPTION_NAMES = _core.option_names()
# The options whose Python argument is not named as in R.
_PYTHON_NAME = {"na.rm": "na_rm", "lambda": "lambda_"}

_LISTS = ("prior_variance_grid", "mixture_weights", "maf")
_NAMED_OPTIONS = {"prior_weights", "X_colmeans", "model_init", "s_init", "slot_prior"}


def susie_rss_control(
    *,
    mismatch_estimator: str = "mle",
    mixture_reference_p: float = 5e-8,
    qc_eigen_tol_rel: float = 1e-3,
    qc_eigen_tol_abs: float = 0.0,
    artifact_threshold: float = 0.1,
    sensitivity_threshold: float = 30.0,
    r_tol: float = 1e-8,
    check_input: bool = False,
    check_prior: bool = True,
) -> RssControl:
    """Build the ``control`` argument of :func:`susie_rss`.

    susieR's ``susie_rss()`` evaluates this call before anything else, so its checks run now. An
    ``RssControl`` built directly, as an R list would be, is checked when the fit reads it.

    Raises:
        ValueError: susieR would stop, with susieR's message.
    """
    control = RssControl(
        mismatch_estimator=mismatch_estimator,
        mixture_reference_p=mixture_reference_p,
        qc_eigen_tol_rel=qc_eigen_tol_rel,
        qc_eigen_tol_abs=qc_eigen_tol_abs,
        artifact_threshold=artifact_threshold,
        sensitivity_threshold=sensitivity_threshold,
        r_tol=r_tol,
        check_input=check_input,
        check_prior=check_prior,
    )
    outcome = _core.rss_control(_control_options(control))
    if outcome["status"] != "ok":
        raise _error(outcome)
    return control


def _options(args: Mapping[str, Any], entry: str) -> dict[str, Any]:
    """The option dictionary the core reads for ``entry``, from a fit function's arguments."""
    if _core.ARMADILLO_REFUSAL and args.get("unmappable_effects") in ("ash", "ash_filter_archived"):
        raise NotImplementedError(_core.ARMADILLO_REFUSAL)
    options = {name: args[_PYTHON_NAME.get(name) or name] for name in _OPTION_NAMES[entry]}
    # A named number is a number to R's checks; only these options keep their names.
    for name in options.keys() - _NAMED_OPTIONS:
        options[name] = _bare(name, options[name])
    options["prior_weights"] = _optional_vector("prior_weights", options["prior_weights"])
    if "slot_prior" in options:
        prior = options["slot_prior"]
        if prior is not None and not isinstance(prior, SlotPrior):
            raise ValueError(
                "slot_prior must be created by slot_prior_betabinom() or slot_prior_poisson(). "
                f"Got class: {type(prior).__name__}"
            )
    for name in _LISTS:
        if name in options:
            options[name] = _floats(name, options[name])
    # susieR tests scaled_prior_variance with is.numeric() after other stops, so a value that is
    # not real numbers reaches the core as given.
    spv = options.get("scaled_prior_variance")
    if spv is not None and np.asarray(spv).dtype.kind in "fiu":
        options["scaled_prior_variance"] = _floats("scaled_prior_variance", spv)
    return options


def _finish(outcome: Mapping[str, Any], *, stacklevel: int = 3) -> SusieFit:
    """Emit a call's messages, then return its fit or raise its error."""
    emit(outcome["messages"], stacklevel=stacklevel)
    _local.handled = dict(outcome.get("handled", {}))
    if outcome["status"] != "ok":
        raise _error(outcome)
    sink = _raw_sink.get()
    if sink is not None:
        sink["ser_trace"] = outcome["ser_trace"]
        sink["seed_after"] = outcome["seed_after"]
        sink.update(_codec.r_layout(outcome["fit"]))
        panels = outcome["fit"].get("panels")
        if panels is not None:
            sink["single_panel_fits"] = [
                None if f is None else _codec.r_layout(f) for f in panels["single_panel_fits"]
            ]
    return _codec.decode_fit(outcome["fit"])


def _fit_entry(
    raw: Callable[_FitArgs, Mapping[str, Any]],
) -> Callable[_FitArgs, SusieFit | PreparedSusie]:
    """Give a fit its public result and let the batch runner call the same body directly."""

    @wraps(raw)
    def fit(*args: _FitArgs.args, **kwargs: _FitArgs.kwargs) -> SusieFit | PreparedSusie:
        outcome = raw(*args, **kwargs)
        if "prepared" in outcome:
            return _prepared(_diagnostic(outcome)["prepared"])
        return _finish(outcome)

    signature = inspect.signature(raw)
    result = SusieFit | PreparedSusie if "init_only" in signature.parameters else SusieFit
    cast(Any, fit).__signature__ = signature.replace(return_annotation=result)
    fit.__annotations__ = {**raw.__annotations__, "return": result}
    _LOCI_FITS[fit] = raw
    return fit


def _fit_only(raw: Callable[_FitArgs, Mapping[str, Any]]) -> Callable[_FitArgs, SusieFit]:
    """Entry points without an init_only mode always return a completed fit."""
    return cast(Callable[_FitArgs, SusieFit], _fit_entry(raw))


# --- the fits -----------------------------------------------------------------------------------


def _panel_list(value: Any) -> bool:
    """Whether an ``R`` or ``X`` argument is a list or tuple, on which susieR stops.

    A list of rows, each a 1-D sequence of numbers, is a matrix written as nested lists and not
    a list of panels.
    """
    if not isinstance(value, (list, tuple)):
        return False
    try:
        return not value or any(np.ndim(v) != 1 for v in value)
    except ValueError:  # a ragged row
        return True


def _panels(name: str, value: Any) -> list[MatPayload] | None:
    """Each panel of a list of ``R`` or ``X`` panels as the core takes it, or None for a single
    matrix."""
    if not _panel_list(value):
        return None
    return [
        panel._matrix if isinstance(panel, LD) else _matrix(name, panel, policy="panel")
        for panel in value
    ]


def _check_variant_order(
    name: str,
    vector: tuple[np.ndarray, list[str] | None],
    *,
    R: Any,
    r_matrix: MatPayload | None,
    X: MatPayload | None,
    r_panels: list[MatPayload] | None = None,
    x_panels: list[MatPayload] | None = None,
    shat: tuple[np.ndarray, list[str] | None] | None = None,
) -> None:
    """Compare the labels already read for the core. Never reorder the caller's data."""
    values, names = vector
    if (
        names is None
        or len(names) != len(values)
        or len(set(names)) != len(names)
        or any(not n.strip() for n in names)
    ):
        raise ValueError(f"Checking variant order requires a unique nonempty name for each {name}")

    def compare(label: str, other: list[str] | None) -> None:
        if other is None:
            raise ValueError(f"Checking variant order requires {len(names)} names for {label}")
        for i, (expected, actual) in enumerate(zip_longest(names, other)):
            if expected != actual:
                raise ValueError(
                    f"Different variant order at index {i} ({name} {expected!r}, {label} {actual!r})"
                )

    if shat is not None and len(shat[0]) != 1:
        compare("shat", shat[1])
    for kind, matrix, panels in (("R", r_matrix, r_panels), ("X", X, x_panels)):
        for i, panel in enumerate(panels if panels is not None else [matrix]):
            if panel is None:
                continue
            label = kind if panels is None else f"{kind}[{i}]"
            _, rows, columns, _ = panel
            compare(f"{label} columns", columns)
            if kind == "R":
                if rows is None:
                    rows = _partial_row_names(R if panels is None else R[i])
                if rows is not None:
                    compare(f"{label} rows", rows)


def _xty(Xty: Any) -> tuple[np.ndarray, list[str] | None]:
    """``Xty`` as a vector. R reads a one-column matrix by position, without its row names."""
    values = _unwrap(Xty)[0]
    if np.ndim(values) == 2 and np.shape(values)[1] == 1:
        return _vector("Xty", _real("Xty", values)[:, 0])
    return _vector("Xty", Xty)


@overload
def susie(
    X: Any, y: Any, *, init_only: Literal[False] = False, **kwargs: Unpack[IndividualOptions]
) -> SusieFit: ...


@overload
def susie(
    X: Any, y: Any, *, init_only: Literal[True], **kwargs: Unpack[IndividualOptions]
) -> PreparedSusie: ...


@_fit_entry
def susie(
    X: Any,
    y: Any,
    *,
    L: float | None = None,
    scaled_prior_variance: Any = 0.2,
    residual_variance: float | None = None,
    prior_weights: Any = None,
    null_weight: float | None = 0.0,
    standardize: bool = True,
    intercept: bool = True,
    estimate_residual_variance: bool = True,
    estimate_residual_method: str = "MoM",
    estimate_prior_variance: bool = True,
    estimate_prior_method: str = "optim",
    prior_variance_grid: Any = None,
    mixture_weights: Any = None,
    unmappable_effects: str = "none",
    check_null_threshold: float = 0.0,
    prior_tol: float = 1e-9,
    residual_variance_upperbound: float = math.inf,
    model_init: Any = None,
    s_init: Any = None,
    coverage: float = 0.95,
    min_abs_corr: float | None = 0.5,
    compute_univariate_zscore: bool = False,
    na_rm: bool = False,
    max_iter: float | None = 100,
    L_greedy: float | None = None,
    greedy_lbf_cutoff: float = 0.1,
    tol: float | None = None,
    convergence_method: str = "elbo",
    verbose: bool = False,
    track_fit: bool = False,
    residual_variance_lowerbound: float | None = None,
    refine: bool = False,
    n_purity: str | float = "auto",
    median_abs_corr: float | None = None,
    cs_extension_corr: float | None = None,
    alpha0: Any = None,
    beta0: Any = None,
    init_only: bool = False,
    slot_prior: Any = None,
    seed: int | None = None,
    n_threads: int | None = None,
) -> Mapping[str, Any]:
    """Fit SuSiE to individual-level data, as susieR's ``susie(X, y, ...)``.

    The options have susieR 2.0.0's names, defaults and meaning, with ``na_rm`` for R's
    ``na.rm`` and ``L=None`` for R's default ``min(10, ncol(X))``. Results are bit-identical
    to susieR on x86_64 Linux.

    Args:
        X: An n by p matrix (dense or SciPy CSC/CSR sparse).
        y: n responses, or an n by 1 matrix.
        seed: R's ``set.seed()`` value for the purity subsample of a large credible set.
            None draws a seed from the operating system.
        n_threads: The most threads the fit may use. None uses every core. The result does
            not depend on it.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: An option or combination the port refuses (see
            ``docs/susier-divergences.md``).
    """
    options = _options(locals(), "susie")
    response, y_is_column = _outcome("y", y)
    return _core.susie(
        _x(X),
        response,
        y_is_column,
        options,
        _control(seed, n_threads),
        **({"prepare": True} if init_only else {}),
    )


@overload
def susie_ss(
    XtX: Any,
    Xty: Any,
    yty: float,
    n: float,
    *,
    init_only: Literal[False] = False,
    **kwargs: Unpack[SuffStatOptions],
) -> SusieFit: ...


@overload
def susie_ss(
    XtX: Any,
    Xty: Any,
    yty: float,
    n: float,
    *,
    init_only: Literal[True],
    **kwargs: Unpack[SuffStatOptions],
) -> PreparedSusie: ...


@_fit_entry
def susie_ss(
    XtX: Any,
    Xty: Any,
    yty: float,
    n: float,
    *,
    L: float | None = None,
    X_colmeans: Any = None,
    y_mean: float | None = None,
    maf: Any = None,
    maf_thresh: float = 0.0,
    check_input: bool = False,
    r_tol: float = 1e-8,
    standardize: bool = True,
    scaled_prior_variance: Any = 0.2,
    residual_variance: float | None = None,
    prior_weights: Any = None,
    null_weight: float | None = 0.0,
    model_init: Any = None,
    s_init: Any = None,
    estimate_residual_variance: bool = True,
    estimate_residual_method: str = "MoM",
    residual_variance_lowerbound: float | None = 0.0,
    residual_variance_upperbound: float = math.inf,
    estimate_prior_variance: bool = True,
    estimate_prior_method: str = "optim",
    prior_variance_grid: Any = None,
    mixture_weights: Any = None,
    unmappable_effects: str = "none",
    check_null_threshold: float = 0.0,
    prior_tol: float = 1e-9,
    max_iter: float | None = 100,
    L_greedy: float | None = None,
    greedy_lbf_cutoff: float = 0.1,
    tol: float | None = None,
    convergence_method: str = "elbo",
    coverage: float = 0.95,
    min_abs_corr: float | None = 0.5,
    n_purity: str | float = "auto",
    median_abs_corr: float | None = None,
    cs_extension_corr: float | None = None,
    verbose: bool = False,
    track_fit: bool = False,
    check_prior: bool = False,
    refine: bool = False,
    alpha0: Any = None,
    beta0: Any = None,
    init_only: bool = False,
    slot_prior: Any = None,
    seed: int | None = None,
    n_threads: int | None = None,
) -> Mapping[str, Any]:
    """Fit SuSiE to sufficient statistics, as susieR's ``susie_ss(XtX, Xty, yty, n, ...)``.

    The options have susieR 2.0.0's names, defaults and meaning. ``X_colmeans=None`` and
    ``y_mean=None`` stand for R's ``NA``. ``r_tol`` only acts with ``check_input``.

    Args:
        XtX: A p by p matrix. A float64 array is read in place when it is Fortran-ordered,
            or C-ordered and symmetric; otherwise it is copied once.
        Xty: p values, or a p by 1 matrix.
        yty: The sum of squares of y.
        n: The sample size. An integer stays an integer, as in R.
        seed: R's ``set.seed()`` value for the purity subsample of a large credible set.
        n_threads: The most threads the fit may use. None uses every core.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: An option or combination the port refuses.
    """
    options = _options(locals(), "susie_ss")
    colmeans = options["X_colmeans"]
    if colmeans is not None:
        values, names, _, _ = _unwrap(colmeans)
        options["X_colmeans"] = _vector("X_colmeans", Named(np.atleast_1d(values), names=names))
    return _core.susie_ss(
        _matrix("XtX", XtX, policy="typed"),
        _xty(Xty),
        float(yty),
        _count(n),
        options,
        _control(seed, n_threads),
        **({"prepare": True} if init_only else {}),
    )


@overload
def susie_rss(
    z: Any = None,
    R: Any = None,
    n: float | None = None,
    *,
    init_only: Literal[False] = False,
    **kwargs: Unpack[RssOptions],
) -> SusieFit: ...


@overload
def susie_rss(
    z: Any = None,
    R: Any = None,
    n: float | None = None,
    *,
    init_only: Literal[True],
    **kwargs: Unpack[RssOptions],
) -> PreparedSusie: ...


@_fit_entry
def susie_rss(
    z: Any = None,
    R: Any = None,
    n: float | None = None,
    *,
    X: Any = None,
    bhat: Any = None,
    shat: Any = None,
    var_y: float | None = None,
    L: float | None = None,
    maf: Any = None,
    maf_thresh: float = 0.0,
    scaled_prior_variance: Any = 0.2,
    residual_variance: float | None = None,
    prior_weights: Any = None,
    null_weight: float | None = 0.0,
    standardize: bool = True,
    estimate_residual_variance: bool = False,
    estimate_residual_method: str = "MoM",
    z_method: str = "wald",
    estimate_prior_variance: bool = True,
    estimate_prior_method: str = "optim",
    prior_variance_grid: Any = None,
    mixture_weights: Any = None,
    unmappable_effects: str = "none",
    check_null_threshold: float = 0.0,
    prior_tol: float = 1e-9,
    residual_variance_lowerbound: float | None = 0.0,
    residual_variance_upperbound: float = math.inf,
    model_init: Any = None,
    s_init: Any = None,
    coverage: float = 0.95,
    min_abs_corr: float | None = 0.5,
    max_iter: float | None = None,
    L_greedy: float | None = None,
    greedy_lbf_cutoff: float = 0.1,
    tol: float | None = None,
    convergence_method: str = "elbo",
    verbose: bool = False,
    track_fit: bool = False,
    n_purity: str | float = "auto",
    median_abs_corr: float | None = None,
    cs_extension_corr: float | None = None,
    refine: bool = False,
    R_finite: ReferenceSize | None = None,
    R_mismatch: str = "none",
    control: RssControl | None = None,
    check_variant_order: bool = False,
    alpha0: Any = None,
    beta0: Any = None,
    init_only: bool = False,
    slot_prior: Any = None,
    seed: int | None = None,
    n_threads: int | None = None,
) -> Mapping[str, Any]:
    """Fit SuSiE to summary statistics, as susieR's ``susie_rss(z, R, n, ...)``.

    The options have susieR 2.0.0's names, defaults and meaning. Give ``z``, or ``bhat`` and
    ``shat``, with the correlation matrix ``R`` or the factor matrix ``X`` whose column
    correlations stand for it.

    Args:
        z: p z-scores.
        R: A p by p correlation matrix, an :class:`LD`, or a list of panels.
        n: The sample size. An integer stays an integer, as in R.
        X: A B by p factor matrix, instead of ``R``, or a list of them.
        R_finite: A sample size shared by all panels, one size per panel, or True to use
            the row counts of ``X``.
        R_mismatch: ``"eb"`` or ``"eb_mix"`` to estimate and absorb a reference mismatch.
        control: The result of :func:`susie_rss_control`.
        check_variant_order: Require matching variant names on the summary statistics
            and reference panels. The default uses positional order, as in susieR.
        seed: R's ``set.seed()`` value for the purity subsample of a large credible set.
        n_threads: The most threads the fit may use. None uses every core.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: An option or combination the port refuses.
    """
    options = _options(locals(), "susie_rss")
    if control is None:
        control = RssControl()
    if not isinstance(control, RssControl):
        raise TypeError("control must come from susie_rss_control()")
    # R_mismatch reads attr(R, "eigen"); an LD supplies it, computing it now if it has not yet.
    # A list of panels never reads it.
    r_list = _panels("R", R)
    x_list = _panels("X", X)
    if r_list is None:
        r_matrix, r_eigen = _ld(
            R,
            decompose=R_mismatch != "none",
            read=lambda name, v: _matrix(name, v, policy="computed"),
        )
    else:
        r_matrix, r_eigen = None, None
    z_arg = _summary_stat("z", z)
    bhat_arg = _summary_stat("bhat", bhat)
    shat_arg = _summary_stat("shat", shat)
    x_matrix = None if X is None or x_list is not None else _matrix("X", X, policy="panel")
    if check_variant_order and (stat := z_arg or bhat_arg) is not None:
        _check_variant_order(
            "z" if z_arg is not None else "bhat",
            stat[0],
            R=R,
            r_matrix=r_matrix,
            X=x_matrix,
            r_panels=r_list,
            x_panels=x_list,
            shat=None if shat_arg is None else shat_arg[0],
        )
    data = {
        "z": z_arg,
        "bhat": bhat_arg,
        "shat": shat_arg,
        "R": r_matrix,
        "R_eigen": r_eigen,
        "R_list": r_list,
        "X_list": x_list,
        "X": x_matrix,
        "n": None if n is None else _count(n),
        "var_y": None if var_y is None else float(var_y),
    }
    return _core.susie_rss(
        data,
        options,
        _control_options(control),
        _control(seed, n_threads),
        **({"prepare": True} if init_only else {}),
    )


def _rss_lambda_options(args: Mapping[str, Any]) -> dict[str, Any]:
    """The option dictionary of ``susie_rss_lambda``."""
    lam = args["lambda_"]
    if isinstance(lam, str) and lam != "estimate":
        raise TypeError('lambda_ must be a number or "estimate"')
    options = _options(args, "susie_rss_lambda")
    # The constructor computes `residual_variance - lambda` before any check, so a logical is a
    # number there.
    rv = _floats("residual_variance", options["residual_variance"])
    options["residual_variance"] = None if rv is None else np.array(rv, dtype=np.float64)
    options["lambda"] = lam if lam is None or isinstance(lam, str) else float(lam)
    return options


@overload
def susie_rss_lambda(
    z: Any = None,
    R: Any = None,
    n: float | None = None,
    *,
    init_only: Literal[False] = False,
    **kwargs: Unpack[RssLambdaOptions],
) -> SusieFit: ...


@overload
def susie_rss_lambda(
    z: Any = None,
    R: Any = None,
    n: float | None = None,
    *,
    init_only: Literal[True],
    **kwargs: Unpack[RssLambdaOptions],
) -> PreparedSusie: ...


@_fit_entry
def susie_rss_lambda(
    z: Any = None,
    R: Any = None,
    n: float | None = None,
    *,
    X: Any = None,
    L: float | None = None,
    lambda_: float | str | None = None,
    maf: Any = None,
    maf_thresh: float = 0.0,
    prior_variance: float = 50.0,
    residual_variance: float | None = None,
    prior_weights: Any = None,
    null_weight: float | None = 0.0,
    intercept_value: float = 0.0,
    estimate_residual_variance: bool = False,
    estimate_residual_method: str = "MLE",
    z_method: str = "wald",
    estimate_prior_variance: bool = True,
    estimate_prior_method: str = "optim",
    prior_variance_grid: Any = None,
    mixture_weights: Any = None,
    check_null_threshold: float = 0.0,
    prior_tol: float = 1e-9,
    residual_variance_lowerbound: float | None = 0.0,
    model_init: Any = None,
    coverage: float = 0.95,
    min_abs_corr: float | None = 0.5,
    max_iter: float | None = None,
    L_greedy: float | None = None,
    greedy_lbf_cutoff: float = 0.1,
    tol: float | None = None,
    convergence_method: str = "elbo",
    verbose: bool = False,
    track_fit: bool = False,
    check_prior: bool = True,
    check_R: bool = True,
    check_z: bool = False,
    check_variant_order: bool = False,
    n_purity: str | float = "auto",
    median_abs_corr: float | None = None,
    cs_extension_corr: float | None = None,
    r_tol: float = 1e-8,
    refine: bool = False,
    init_only: bool = False,
    slot_prior: Any = None,
    seed: int | None = None,
    n_threads: int | None = None,
) -> Mapping[str, Any]:
    """Fit SuSiE under the regularized RSS likelihood, as susieR's ``susie_rss_lambda``.

    The likelihood is ``z ~ N(R b, sigma2 R + lambda I)`` (Zou et al. 2022), fitted in the
    eigenbasis of ``R``. The options have susieR 2.0.0's names, defaults and meaning.

    Args:
        z: p z-scores.
        R: A p by p correlation matrix, or an :class:`LD`.
        n: The sample size, used to adjust the z-scores. Optional.
        X: A B by p factor matrix instead of ``R``.
        lambda_: R's ``lambda``, which is required: a number, or ``"estimate"``.
        check_variant_order: Require the variant names on ``z`` to match the reference panel.
        seed: R's ``set.seed()`` value for the purity subsample of a large credible set.
        n_threads: The most threads the fit may use. None uses every core.

    Raises:
        ValueError: susieR would stop, with susieR's message; a missing ``lambda_`` is one.
        NotImplementedError: An option the port does not cover yet, as for :func:`susie`.
    """
    # susie_rss_lambda() stops on a missing lambda before it reads any other argument.
    _diagnostic(_core.require_lambda(lambda_))
    options = _rss_lambda_options(locals())
    # The constructor always decomposes R itself, so an LD shares the one it computed and
    # never one the caller attached. A list of panels reaches susieR's stop in the core.
    r_list, x_list = _panel_list(R), _panel_list(X)
    r_matrix, r_eigen = (
        (None, None)
        if r_list
        else _ld(
            R,
            decompose=True,
            supplied=False,
            read=lambda name, v: _matrix(name, v, policy="computed"),
        )
    )
    if z is not None:
        values, names, _, _ = _unwrap(z)
        z = Named(np.atleast_1d(values), names=names)
    z_arg = _optional_vector("z", z)
    x_matrix = None if X is None or x_list else _matrix("X", X, policy="computed")
    if check_variant_order and z_arg is not None:
        _check_variant_order("z", z_arg, R=R, r_matrix=r_matrix, X=x_matrix)
    data = {
        "z": z_arg,
        "R": r_matrix,
        "R_eigen": r_eigen,
        "R_list": r_list,
        "X": x_matrix,
        "X_list": x_list,
        "n": None if n is None else _count(n),
    }
    return _core.susie_rss_lambda(
        data, options, _control(seed, n_threads), **({"prepare": True} if init_only else {})
    )


# --- wrappers and helpers -----------------------------------------------------------------------

# The arguments of susie() a wrapper sets itself. R stops when `...` names one of them.
_AUTO_SETS = (
    "L",
    "residual_variance",
    "scaled_prior_variance",
    "estimate_residual_variance",
    "estimate_prior_variance",
    "model_init",
)
_MAD_SETS = ("residual_variance", "estimate_residual_variance")


def _passed_on(function: str, passed: Mapping[str, Any], sets: Sequence[str]) -> dict[str, Any]:
    """susie()'s arguments for a wrapper: its defaults under what the caller passed on."""
    for name in passed:
        if name in sets:
            raise TypeError(f"{function}() sets {name} itself")
        if name not in _SUSIE_DEFAULTS:
            raise TypeError(f"{function}() got an unexpected keyword argument {name!r}")
    return {**_SUSIE_DEFAULTS, **passed}


@_fit_only
def susie_auto(
    X: Any,
    y: Any,
    *,
    L_init: int = 1,
    L_max: float = 512,
    verbose: bool = False,
    init_tol: float | None = 1.0,
    standardize: bool = True,
    intercept: bool = True,
    max_iter: float = 100,
    tol: float | None = 1e-2,
    seed: int | None = None,
    n_threads: int | None = None,
    **susie_args: Any,
) -> Mapping[str, Any]:
    """Fit SuSiE with an automatic choice of ``L``, as susieR's ``susie_auto(X, y, ...)``."""
    args = _passed_on("susie_auto", susie_args, _AUTO_SETS)
    if args["init_only"]:
        raise NotImplementedError("init_only=True with susie_auto")
    args.update(standardize=standardize, intercept=intercept, max_iter=max_iter)
    options = _options(args, "susie")
    auto = {
        "L_init": _whole("L_init", L_init, 1),
        "L_max": float(L_max),
        "init_tol": init_tol,
        "standardize": standardize,
        "intercept": intercept,
        "max_iter": float(max_iter),
        "tol": tol,
    }
    return _core.susie_auto(_x(X), _vector("y", y), auto, options, _control(seed, n_threads))


@overload
def susie_trendfilter(
    y: Any,
    *,
    order: int = 0,
    standardize: bool = False,
    use_mad: bool = True,
    init_only: Literal[False] = False,
    seed: int | None = None,
    n_threads: int | None = None,
    **susie_args: Any,
) -> SusieFit: ...


@overload
def susie_trendfilter(
    y: Any,
    *,
    order: int = 0,
    standardize: bool = False,
    use_mad: bool = True,
    init_only: Literal[True],
    seed: int | None = None,
    n_threads: int | None = None,
    **susie_args: Any,
) -> PreparedSusie: ...


@_fit_entry
def susie_trendfilter(
    y: Any,
    *,
    order: int = 0,
    standardize: bool = False,
    use_mad: bool = True,
    init_only: bool = False,
    seed: int | None = None,
    n_threads: int | None = None,
    **susie_args: Any,
) -> Mapping[str, Any]:
    """Fit SuSiE to a trend-filtering problem, as susieR's ``susie_trendfilter(y, ...)``."""
    # R skips the MAD start when model_init is passed at all, None included, because it tests
    # `"model_init" %in% names(list(...))`. With the start, R's first susie() call sets the
    # residual variance itself.
    mad_start = bool(use_mad) and "model_init" not in susie_args
    args = _passed_on("susie_trendfilter", susie_args, _MAD_SETS if mad_start else ())
    args["standardize"] = standardize
    options = _options(args, "susie")
    return _core.susie_trendfilter(
        _vector("y", y),
        _whole("order", order, 0),
        mad_start,
        options,
        _control(seed, n_threads),
        **({"prepare": True} if init_only else {}),
    )


def susie_init_coef(coef_index: Any, coef_value: Any, p: float) -> SusieInit:
    """Build a ``model_init`` from coefficients, as susieR's ``susie_init_coef``.

    Effect i puts all of its inclusion probability on variable ``coef_index[i]`` and its mean
    at ``coef_value[i]``.
    """
    # R indexes these arguments linearly, including when they carry matrix dimensions.
    index = np.ma.asarray(coef_index).ravel(order="F")
    if index.size and (index.dtype.kind not in "iu" or (index < 0).any()):
        raise ValueError("coef_index must hold non-negative integers")
    value = _real("coef_value", coef_value).astype(np.float64).ravel(order="F").tolist()
    try:
        columns = float(p)
    except OverflowError:
        columns = np.inf if p > 0 else -np.inf
    indices = [None if i is None else _codec.to_r(int(i)) for i in index.tolist()]
    outcome = _diagnostic(_core.susie_init_coef(indices, value, columns))
    return SusieInit(alpha=outcome["alpha"], mu=outcome["mu"], mu2=outcome["mu2"])


@_fit_only
def susie_ser(
    z: Any = None,
    bhat: Any = None,
    shat: Any = None,
    n: float | None = None,
    var_y: float | None = None,
    *,
    prior_variance: float = 50.0,
    scaled_prior_variance: float = 0.2,
    prior_weights: Any = None,
    null_weight: float | None = 0.0,
    estimate_prior_method: str = "optim",
    check_null_threshold: float = 0.0,
    prior_tol: float = 1e-9,
    coverage: float | None = 0.95,
    ethres: float | None = None,
    seed: int | None = None,
    n_threads: int | None = None,
) -> Mapping[str, Any]:
    """Fit a single-effect regression (SER) from marginal summary statistics, as susieR's
    ``susie_ser(z, bhat, shat, n, var_y, ...)``."""
    options = _options(locals(), "susie_ser")
    data = {
        "z": _summary_stat("z", z),
        "bhat": _summary_stat("bhat", bhat),
        "shat": _summary_stat("shat", shat),
        "n": None if n is None else _bare("n", n),
        "var_y": None if var_y is None else _bare("var_y", var_y),
    }
    return _core.susie_ser(data, options, _control(seed, n_threads))


# --- independent loci ---------------------------------------------------------------------------


def _cores() -> int:
    """The cores this process may run on (respecting CPU affinity / container limits)."""
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        return len(sched_getaffinity(0))
    return os.cpu_count() or 1


def fit_loci(
    fit: Callable[..., SusieFit | PreparedSusie],
    loci: Sequence[Mapping[str, Any]],
    *,
    n_threads: int | None = None,
) -> list[SusieFit]:
    """Fit independent loci concurrently under one thread budget.

    Each locus is fitted exactly as ``fit(**locus)`` would fit it, so every result has the
    bits of the serial fit. Loci run on up to ``n_threads`` worker threads, and each fit gets
    an equal share of the budget, so concurrent loci times threads per fit never exceeds it.

    Args:
        fit: :func:`susie`, :func:`susie_ss`, :func:`susie_rss`, :func:`susie_rss_lambda`,
            :func:`susie_ser`, :func:`susie_auto` or :func:`susie_trendfilter`.
        loci: One mapping of that function's arguments per locus. ``n_threads`` is set here.
        n_threads: The thread budget for all loci together. None uses every core the process
            may run on.

    Returns:
        The fits, in the order of ``loci``.

    Raises:
        The error of the first locus that failed, after the messages of the loci before it.
    """
    raw = _LOCI_FITS.get(fit)
    if raw is None:
        raise TypeError(
            "fit must be susie, susie_ss, susie_rss, susie_rss_lambda, susie_ser, "
            "susie_auto or susie_trendfilter"
        )
    loci = list(loci)
    if not loci:
        return []
    budget = _threads(n_threads) or _cores()
    workers = min(len(loci), budget)
    share = budget // workers

    def one(locus: Mapping[str, Any]) -> Mapping[str, Any]:
        if "n_threads" in locus:
            raise TypeError("n_threads is set for all loci together, not per locus")
        if locus.get("init_only"):
            raise NotImplementedError("init_only=True with fit_loci")
        return raw(**locus, n_threads=share)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_caught(one), loci))
    fits = []
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
        fits.append(_finish(outcome))
    return fits


def _caught(call: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Return a locus's argument error as a value, so that loci before it still report."""

    def run(argument: Any) -> Any:
        try:
            return call(argument)
        except Exception as error:  # noqa: BLE001 - re-raised in locus order by fit_loci
            return error

    return run


_SUSIE_DEFAULTS = {
    p.name: p.default
    for p in inspect.signature(susie).parameters.values()
    if p.default is not p.empty
}
