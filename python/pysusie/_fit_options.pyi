"""Keyword arguments shared by the two init_only overloads of each fit."""

from typing import Any

from typing_extensions import TypedDict

from ._types import ReferenceSize, RssControl

class _FitOptions(TypedDict, total=False):
    L: float | None
    residual_variance: float | None
    prior_weights: Any
    null_weight: float | None
    estimate_residual_variance: bool
    estimate_residual_method: str
    estimate_prior_variance: bool
    estimate_prior_method: str
    prior_variance_grid: Any
    mixture_weights: Any
    check_null_threshold: float
    prior_tol: float
    model_init: Any
    coverage: float
    min_abs_corr: float | None
    max_iter: float | None
    L_greedy: float | None
    greedy_lbf_cutoff: float
    tol: float | None
    convergence_method: str
    verbose: bool
    track_fit: bool
    residual_variance_lowerbound: float | None
    refine: bool
    n_purity: str | float
    median_abs_corr: float | None
    cs_extension_corr: float | None
    slot_prior: Any
    seed: int | None
    n_threads: int | None

class _ScaledOptions(_FitOptions, total=False):
    scaled_prior_variance: Any
    standardize: bool
    unmappable_effects: str
    residual_variance_upperbound: float
    s_init: Any
    alpha0: Any
    beta0: Any

class IndividualOptions(_ScaledOptions, total=False, closed=True):
    intercept: bool
    compute_univariate_zscore: bool
    na_rm: bool

class SuffStatOptions(_ScaledOptions, total=False, closed=True):
    X_colmeans: Any
    y_mean: float | None
    maf: Any
    maf_thresh: float
    check_input: bool
    check_prior: bool
    r_tol: float

class RssOptions(_ScaledOptions, total=False, closed=True):
    X: Any
    bhat: Any
    shat: Any
    var_y: float | None
    maf: Any
    maf_thresh: float
    z_method: str
    R_finite: ReferenceSize | None
    R_mismatch: str
    control: RssControl | None
    check_variant_order: bool

class RssLambdaOptions(_FitOptions, total=False, closed=True):
    X: Any
    lambda_: float | str | None
    maf: Any
    maf_thresh: float
    prior_variance: float
    intercept_value: float
    z_method: str
    check_prior: bool
    check_R: bool
    check_z: bool
    check_variant_order: bool
    r_tol: float
