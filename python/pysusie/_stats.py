"""Univariate regression and sufficient-statistics helpers over the Rust core:
``univariate_regression``, ``calc_z``, ``compute_marginal_bhat_shat`` and ``compute_suff_stat``.

Every reduction and linear-algebra step runs in Rust in R's operation order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _core
from ._marshal import _diagnostic, _matrix, _optional_vector, _outcome, _unwrap, _x
from ._sparse import is_sparse

# R's NA_real_ quiet NaN payload, exported from susie-core so masked entries in X/Z preserve the
# NA vs NaN distinction in univariate_regression() and calc_z().
_NA_REAL = _core.NA_REAL

__all__ = [
    "MarginalStats",
    "SuffStat",
    "UnivariateRegression",
    "calc_z",
    "compute_marginal_bhat_shat",
    "compute_suff_stat",
    "is_symmetric_matrix",
    "univariate_regression",
]


def is_symmetric_matrix(x: Any) -> bool:
    """Check symmetry as susieR does for dense and compressed sparse matrices.

    Dense numeric inputs use Rfast's exact comparison. Sparse matrices use Matrix's comparison
    of mirrored entries, including implicit zeros. Matrix labels do not affect the result.
    """
    values, *_ = _unwrap(x)
    if not is_sparse(values):
        values = np.asarray(values)
        if values.ndim != 2:
            raise ValueError("x must be a two-dimensional matrix")
        if values.dtype.kind == "c":
            raise TypeError("x must contain real, logical, or character values")
        if values.dtype.kind in "SUO":
            return bool(np.array_equal(values, values.T))
    return bool(_diagnostic(_core.is_symmetric_matrix(_x(x, policy="strict")))["value"])


def _flag(name: str, value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(f"{name} must be True or False, got {type(value).__name__}")


def _optional_scalar(name: str, value: Any) -> float | None:
    """One real scalar (including length-1 1-D arrays and masked scalars), or None."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number or None, got {type(value).__name__}")
    if np.ma.isMaskedArray(value):
        if value.dtype.kind not in "iuf":
            raise TypeError(f"{name} must be a real number or None, got {value.dtype}")
        if value.size != 1:
            raise ValueError(f"{name} must be a scalar, got shape {value.shape}")
        if np.ma.is_masked(value):
            return float(_NA_REAL)
        return float(np.asarray(value).reshape(-1)[0])
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real number or None, got {array.dtype}")
    if array.size != 1:
        raise ValueError(f"{name} must be a scalar, got shape {array.shape}")
    return float(array.reshape(-1)[0])


def _matrix_na(name: str, value: Any) -> Any:
    """Dense matrix materializing masked entries as R's NA_real_ instead of IEEE NaN."""
    return _matrix(name, value, masked_fill=_NA_REAL)


@dataclass(frozen=True, eq=False)
class UnivariateRegression:
    """The result of :func:`univariate_regression`, susieR's list.

    Attributes:
        betahat: Least-squares slope estimate for each column of ``X``.
        sebetahat: Standard error of each slope estimate.
        residuals: ``y`` after regressing out ``Z`` when ``return_residuals=True`` and ``Z`` is
            given; otherwise None. An n by 1 array when ``y`` was a one-column matrix.
    """

    betahat: np.ndarray
    sebetahat: np.ndarray
    residuals: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class MarginalStats:
    """The result of :func:`compute_marginal_bhat_shat`, susieR's list of J by T matrices.

    Attributes:
        Bhat: Marginal OLS slope estimates, J by T in Fortran order.
        Shat: Standard errors of the slope estimates, J by T in Fortran order.
    """

    Bhat: np.ndarray
    Shat: np.ndarray


@dataclass(frozen=True, eq=False)
class SuffStat:
    """Sufficient statistics from individual-level data, as :func:`compute_suff_stat` returns them.

    Pass its fields to :func:`susie_ss`.

    Attributes:
        XtX: Centered (and optionally standardized) ``X'X``, p by p in Fortran order.
        Xty: Centered (and optionally standardized) ``X'y``, length p.
        yty: Centered sum of squares of ``y``.
        n: Number of observations.
        y_mean: Mean of ``y``.
        X_colmeans: Column means of ``X``, length p.
    """

    XtX: np.ndarray
    Xty: np.ndarray
    yty: float
    n: int
    y_mean: float
    X_colmeans: np.ndarray


def univariate_regression(
    X: Any,
    y: Any,
    Z: Any = None,
    center: bool = True,
    scale: bool = False,
    return_residuals: bool = False,
    method: str = "lmfit",
) -> UnivariateRegression:
    """Perform univariate linear regression separately for each column of ``X``.

    Matches susieR's ``univariate_regression(X, y, Z, center, scale, return_residuals, method)``
    bit for bit, including the fallback to ``summary(lm(y ~ X[, i]))`` on a constant or
    degenerate column.

    Args:
        X: An n by p dense matrix of regressors.
        y: An n-vector (or n by 1 matrix) of responses. Missing values drop their rows.
        Z: Optional n by k matrix of covariates regressed out of ``y`` first.
        center: Whether to center ``X``, ``y`` and ``Z``.
        scale: Whether to scale ``X`` (and ``Z`` when ``center=True``) by its column standard
            deviation, or root-mean-square when ``center=False``.
        return_residuals: Whether to return the covariate-adjusted ``y`` when ``Z`` is given.
        method: ``"lmfit"`` (default) or ``"sumstats"``. Unique prefixes are accepted, as in R.

    Returns:
        :class:`UnivariateRegression` with ``betahat``, ``sebetahat`` and optional ``residuals``.

    Raises:
        ValueError: susieR would stop, with susieR's message, or ``y`` has the wrong length.
        NotImplementedError: A sparse ``X``, a multi-column ``y``, or a ``y`` with missing
            values that leaves zero rows (or one row with ``p > 1``).
    """
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}")
    y_arg, y_is_matrix = _outcome("y", y)
    z_arg = None if Z is None else _matrix_na("Z", Z)
    out = _diagnostic(
        _core.univariate_regression(
            _matrix_na("X", X),
            y_arg,
            y_is_matrix,
            z_arg,
            {
                "center": _flag("center", center),
                "scale": _flag("scale", scale),
                "return_residuals": _flag("return_residuals", return_residuals),
                "method": method,
            },
        )
    )
    return UnivariateRegression(
        betahat=out["betahat"],
        sebetahat=out["sebetahat"],
        residuals=out["residuals"],
    )


def calc_z(X: Any, Y: Any, center: bool = False, scale: bool = False) -> np.ndarray:
    """Compute univariate regression z-scores, as susieR's ``calc_z(X, Y, center, scale)``.

    Args:
        X: An n by p dense matrix of regressors.
        Y: An n-vector or an n by T matrix of responses.
        center: Whether to center ``X`` and ``Y`` (False by default, matching susieR).
        scale: Whether to scale ``X`` (False by default, matching susieR).

    Returns:
        A length-p array when ``Y`` is 1-D, or a p by T Fortran-ordered array when ``Y`` is 2-D.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: A sparse ``X``, or an unsupported ``univariate_regression`` case.
    """
    y_arg, y_is_matrix = _outcome("Y", Y)
    out = _diagnostic(
        _core.calc_z(
            _matrix_na("X", X),
            y_arg,
            y_is_matrix,
            _flag("center", center),
            _flag("scale", scale),
        )
    )
    return out["value"]


def compute_marginal_bhat_shat(
    X: Any,
    Y: Any,
    predictor_weights: Any = None,
    sigma2: float | None = None,
) -> MarginalStats:
    """Per-position marginal OLS estimates and standard errors, as susieR's
    ``compute_marginal_bhat_shat(X, Y, predictor_weights, sigma2)``.

    ``X`` is assumed column-centered (no intercept in each per-column regression).

    Args:
        X: An n by J dense matrix of regressors.
        Y: An n-vector (treated as n by 1) or an n by T matrix of responses.
        predictor_weights: Optional length-J vector of ``colSums(X^2)``.
        sigma2: Optional known residual variance. When None, ``Shat`` uses the empirical
            residual standard error per ``(j, t)`` pair.

    Returns:
        :class:`MarginalStats` with J by T Fortran-ordered arrays ``Bhat`` and ``Shat``.

    Raises:
        ValueError: susieR would stop, with susieR's message, or ``predictor_weights`` has the
            wrong length.
        NotImplementedError: A sparse ``X`` or ``Y``.
    """
    y_arg, y_is_matrix = _outcome("Y", Y)
    pw = _optional_vector("predictor_weights", predictor_weights)
    s2 = _optional_scalar("sigma2", sigma2)
    out = _diagnostic(_core.compute_marginal_bhat_shat(_matrix("X", X), y_arg, y_is_matrix, pw, s2))
    return MarginalStats(Bhat=out["Bhat"], Shat=out["Shat"])


def compute_suff_stat(X: Any, y: Any, standardize: bool = False) -> SuffStat:
    """Compute sufficient statistics for :func:`susie_ss`, as susieR's
    ``compute_suff_stat(X, y, standardize)``.

    Args:
        X: An n by p dense, CSC, or CSR matrix of regressors.
        y: An n-vector (or a conformable 1 by n row matrix) of responses. Non-conformable 2-D
            shapes such as an n by 1 column matrix (for ``n > 1``) stop with
            ``"non-conformable arguments"``, as in susieR.
        standardize: Whether to divide ``XtX`` (rows and columns) and ``Xty`` by the column
            standard deviations of ``X``.

    Returns:
        :class:`SuffStat` with ``XtX``, ``Xty``, ``yty``, ``n``, ``y_mean`` and ``X_colmeans``.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: A sparse ``y`` or a triplet-format sparse ``X``.
    """
    y_arg, y_is_matrix = _outcome("y", y)
    out = _diagnostic(
        _core.compute_suff_stat(
            _x(X, policy="strict"), y_arg, y_is_matrix, _flag("standardize", standardize)
        )
    )
    return SuffStat(
        XtX=out["XtX"],
        Xty=out["Xty"],
        yty=out["yty"],
        n=out["n"],
        y_mean=out["y_mean"],
        X_colmeans=out["X_colmeans"],
    )
