"""``mr_ash``, ``mr_ash_rss`` and their helpers over the Rust core: susieR's ``mr.ash``,
``mr.ash.rss``, ``coef`` and ``predict`` for a ``mr.ash`` fit, ``get.full.posterior``,
``univar.order``, ``absolute.order`` and ``path.order``, under names without dots.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _codec, _core
from ._marshal import (
    _diagnostic,
    _doubles,
    _frozen,
    _matrix,
    _newx,
    _optional_doubles,
    _real,
)

__all__ = [
    "FullPosterior",
    "MrAshData",
    "MrAshFit",
    "MrAshRssFit",
    "absolute_order",
    "get_full_posterior",
    "mr_ash",
    "mr_ash_rss",
    "path_order",
    "univar_order",
]


@dataclass(frozen=True, eq=False)
class MrAshData:
    """``fit$data``: what ``mr_ash`` made of ``X`` and ``y`` before its coordinate ascent.

    Attributes:
        X: ``X`` centered when the fit has an intercept and scaled when it standardizes.
        y: ``y`` less its mean when the fit has an intercept.
        Z: The column of ones of the intercept, or None without one.
        ZtZiZX: The column means of ``X``, a 1 by p matrix, with an intercept; p zeros without.
        ZtZiZy: The mean of ``y`` with an intercept, 0 without.
        w: The column sums of squares of ``X`` as the fit holds it.
        sa2: The mixture variances the fit used.
        scaled_center: R's ``attr(X, "scaled:center")``, or None.
        scaled_scale: R's ``attr(X, "scaled:scale")``, or None.
    """

    X: np.ndarray
    y: np.ndarray
    Z: np.ndarray | None
    ZtZiZX: np.ndarray
    ZtZiZy: float
    w: np.ndarray
    sa2: np.ndarray
    scaled_center: np.ndarray | None
    scaled_scale: np.ndarray | None


@dataclass(frozen=True, eq=False)
class MrAshFit:
    """A ``mr.ash`` fit.

    Attributes:
        beta: The posterior mean coefficients, on the scale of the ``X`` the caller passed.
        sigma2: The residual variance.
        pi: The mixture proportions.
        iter: The number of sweeps.
        varobj: The variational objective after each sweep.
        intercept: The intercept, 0 without one.
        data: See :class:`MrAshData`.
        update_order: The 0-based column each update read, sweep after sweep.
    """

    beta: np.ndarray
    sigma2: float
    pi: np.ndarray
    iter: int
    varobj: np.ndarray
    intercept: float
    data: MrAshData
    update_order: np.ndarray

    def coef(self) -> np.ndarray:
        """susieR's ``coef.mr.ash``: the intercept, then the p coefficients."""
        return np.concatenate([[self.intercept], self.beta])

    def predict(self, newx: Any = None, type: str = "response") -> np.ndarray | None:
        """susieR's ``predict.mr.ash``.

        Args:
            newx: An n by p matrix, or a 1-D array multiplied as R's ``%*%`` multiplies a vector:
                p entries predict one observation, and one entry gives the outer product.
            type: ``"response"`` for ``intercept + newx @ beta``, ``"coefficients"`` for
                :meth:`coef`. R's partial matching applies.

        Returns:
            With ``type = "response"`` and no ``newx``, None: susieR returns ``fit$fitted``,
            which no fit holds.

        Raises:
            ValueError: susieR would stop, with susieR's message.
        """
        kind = _diagnostic(_core.predict_type(type, newx is not None))["value"]
        if kind == "coefficients":
            return self.coef()
        if newx is None:
            return None
        matrix, newx_is_vector = _newx(newx)
        outcome = _core.mr_ash_predict(
            self.beta.tolist(), float(self.intercept), matrix, newx_is_vector
        )
        return _diagnostic(outcome)["value"]


@dataclass(frozen=True, eq=False)
class FullPosterior:
    """``get.full.posterior(fit)``: p by K matrices, one row per variable.

    Attributes:
        phi: The posterior probability of each mixture component.
        m: The posterior mean given each component.
        s2: The posterior variance given each component.
    """

    phi: np.ndarray
    m: np.ndarray
    s2: np.ndarray


def _refuse_unstable_armadillo() -> None:
    """Raise before any conversion where the platform's oracle has no stable mr.ash reference."""
    if _core.ARMADILLO_REFUSAL:
        raise NotImplementedError(_core.ARMADILLO_REFUSAL)


def _update_order(update_order: Any) -> Any:
    """``update_order`` as the core takes it: None, ``"random"`` or R's 1-based columns."""
    if update_order is None:
        return None
    if isinstance(update_order, str):
        if update_order != "random":
            # susieR then reaches caisa_cpp without an order and stops on object 'o'.
            raise NotImplementedError(
                f'update_order = "{update_order}" is not supported; susieR fails on any string '
                'other than "random"'
            )
        return update_order
    columns = np.atleast_1d(np.ma.asarray(update_order))
    if columns.ndim != 1 or columns.dtype.kind not in "iu":
        raise TypeError('update_order must be None, "random" or a 1-D array of column indices')
    return _codec.to_r_order(_real("update_order", columns))


def mr_ash(
    X: Any,
    y: Any,
    Z: Any = None,
    sa2: Any = None,
    method_q: str = "sigma_dep_q",
    method_g: str = "caisa",
    max_iter: float = 1000,
    min_iter: float = 1,
    beta_init: Any = None,
    update_pi: bool = True,
    pi: Any = None,
    update_sigma2: bool = True,
    sigma2: float | None = None,
    update_order: Any = None,
    standardize: bool = False,
    intercept: bool = True,
    tol: Mapping[str, float] | None = None,
    verbose: bool = True,
) -> MrAshFit:
    """Fit a multiple regression with an adaptive shrinkage prior, as susieR's ``mr.ash``.

    Each coefficient has a prior that mixes normals of variances ``sigma2 * sa2``, whose
    proportions ``pi`` the fit estimates, and coordinate ascent fits the variational posterior.

    Args:
        X: An n by p matrix.
        y: n responses.
        Z: Covariates. susieR stops on any, and so does the port.
        sa2: The mixture variances, the first 0. By default 25 on a grid scaled by the median
            column sum of squares.
        method_q: ``"sigma_dep_q"`` or ``"sigma_indep_q"``, how the residual variance updates.
        method_g: ``"caisa"``, ``"accelerate"`` or ``"block"``. susieR checks the name and runs
            ``"caisa"`` for each.
        max_iter: The most sweeps.
        min_iter: The fewest sweeps before the fit may stop.
        beta_init: Starting coefficients, on the scale of ``X``.
        update_pi: Whether to estimate the mixture proportions.
        pi: Starting proportions, one per mixture variance.
        update_sigma2: Whether to estimate the residual variance.
        sigma2: The starting residual variance; by default the variance of the residuals.
        update_order: None for the columns in turn, ``"random"`` for a permutation per
            sweep, or 0-based column indices that each sweep reads on from where the last
            stopped, the whole list over again once it runs out.
        standardize: Whether to scale the columns of ``X`` first.
        intercept: Whether to fit an intercept.
        tol: ``convtol`` (default 1e-4) and ``epstol`` (default 1e-12).
        verbose: Print susieR's line on where the fit stopped.

    ``update_order = "random"`` draws from Armadillo's generator, which susieR holds once per
    R process and ``set.seed`` never reaches. This package holds one per Python process, so the
    k-th such fit of a fresh Python process uses the order of the k-th such fit of a fresh R
    process, when the earlier ones have the same p and ``max_iter``.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: susieR fails by accident on this input, or returns a fit of
            missing values. Also on macOS arm64, whose oracle has no stable reference for
            susieR's Armadillo code.
    """
    _refuse_unstable_armadillo()
    tolerances = {"convtol": 1e-4, "epstol": 1e-12}
    for key, value in (tol or {}).items():
        if key not in tolerances:
            raise TypeError(f"tol has no entry {key!r}; it takes convtol and epstol")
        tolerances[key] = float(value)
    outcome = _core.mr_ash(
        _matrix("X", X),
        _doubles("y", y),
        {
            "sa2": _optional_doubles("sa2", sa2),
            "z_given": Z is not None,
            "method_q": str(method_q),
            "method_g": str(method_g),
            "max_iter": float(max_iter),
            "min_iter": float(min_iter),
            "beta_init": _optional_doubles("beta_init", beta_init),
            "update_pi": bool(update_pi),
            "pi": _optional_doubles("pi", pi),
            "update_sigma2": bool(update_sigma2),
            "sigma2": None if sigma2 is None else float(sigma2),
            "update_order": _update_order(update_order),
            "standardize": bool(standardize),
            "intercept": bool(intercept),
            "convtol": tolerances["convtol"],
            "epstol": tolerances["epstol"],
        },
    )
    _diagnostic(outcome)
    if verbose:
        print(outcome["terminated"])
    n, p = outcome["X"].shape
    period, times = outcome["update_order"]
    center, scale = outcome["scaled_center"], outcome["scaled_scale"]
    ztzi_zx = outcome["ZtZiZX"]
    data = MrAshData(
        X=outcome["X"],
        y=outcome["y"],
        Z=_frozen(np.ones((n, 1), order="F")) if outcome["has_z"] else None,
        ZtZiZX=ztzi_zx.reshape(1, p) if outcome["has_z"] else ztzi_zx,
        ZtZiZy=outcome["ZtZiZy"],
        w=outcome["w"],
        sa2=outcome["sa2"],
        scaled_center=None if center is None else _frozen(np.array(center)),
        scaled_scale=None if scale is None else _frozen(np.array(scale)),
    )
    return MrAshFit(
        beta=outcome["beta"],
        sigma2=outcome["sigma2"],
        pi=outcome["pi"],
        iter=outcome["iter"],
        varobj=outcome["varobj"],
        intercept=outcome["intercept"],
        data=data,
        update_order=_frozen(np.tile(np.asarray(period, dtype=np.int32), times)),
    )


def get_full_posterior(fit: MrAshFit) -> FullPosterior:
    """The variational posterior of each coefficient, as susieR's ``get.full.posterior``.

    It reads ``fit.beta`` against ``fit.data.X``, as susieR does, so after ``standardize`` the
    coefficients and the matrix are on different scales.
    """
    d = fit.data
    outcome = _diagnostic(
        _core.mr_ash_full_posterior(
            {
                "x": _matrix("X", d.X),
                "y": d.y.tolist(),
                "w": d.w.tolist(),
                "sa2": d.sa2.tolist(),
                "beta": fit.beta.tolist(),
                "sigma2": float(fit.sigma2),
                "pi": fit.pi.tolist(),
            }
        )
    )
    return FullPosterior(phi=outcome["phi"], m=outcome["m"], s2=outcome["s2"])


def univar_order(X: Any, y: Any) -> np.ndarray:
    """The columns of ``X`` by decreasing ``|X'y| / colMeans(X^2)``, from 0, as susieR's
    ``univar.order``. Equal values keep their order.
    """
    outcome = _diagnostic(_core.univar_order(_matrix("X", X), _doubles("y", y)))
    return np.asarray(outcome["value"], dtype=np.int64)


def absolute_order(beta: Any) -> np.ndarray:
    """The coefficients by decreasing magnitude, from 0, as susieR's ``absolute.order``.
    Equal values keep their order and missing values come last.
    """
    return np.asarray(_core.absolute_order(_doubles("beta", beta)), dtype=np.int64)


def path_order(coefficients: Any) -> np.ndarray:
    """The variables in the order they enter a regularization path, from 0, as susieR's
    ``path.order``.

    Args:
        coefficients: ``coef(fit)`` of a penalized regression: the intercept in the first row
            and one column per penalty, from the strongest.

    susieR adds a later column's new variables only when one of that column's variables
    entered before, and the port keeps that.
    """
    outcome = _diagnostic(_core.path_order(_matrix("coefficients", coefficients)))
    return np.asarray(outcome["value"], dtype=np.int64)


@dataclass(frozen=True, eq=False)
class MrAshRssFit:
    """A ``mr.ash.rss`` fit.

    Attributes:
        mu1: The posterior mean coefficients, also as ``beta``.
        sigma2_1: Their posterior variances.
        w1: The posterior probability of each mixture component, p by K.
        sigma2_e: The residual variance, also as ``sigma2``.
        w0: The mixture weights, also as ``pi``.
        ELBO: The evidence lower bound after the last iteration.
        iter: The number of iterations.
        varobj: The ELBO after each iteration.
    """

    mu1: np.ndarray
    sigma2_1: np.ndarray
    w1: np.ndarray
    sigma2_e: float
    w0: np.ndarray
    ELBO: float
    iter: int
    varobj: np.ndarray

    @property
    def beta(self) -> np.ndarray:
        return self.mu1

    @property
    def sigma2(self) -> float:
        return self.sigma2_e

    @property
    def pi(self) -> np.ndarray:
        return self.w0


def mr_ash_rss(
    bhat: Any,
    shat: Any,
    R: Any,
    var_y: float | None,
    n: float,
    s0: Any,
    w0: Any,
    sigma2_e: float | None = None,
    mu1_init: Any = None,
    tol: float = 1e-8,
    max_iter: float = 100000,
    z: Any = None,
    update_w0: bool = True,
    update_sigma: bool = True,
    compute_ELBO: bool = True,
    standardize: bool = False,
) -> MrAshRssFit:
    """Fit ``mr_ash`` from summary statistics, as susieR's ``mr.ash.rss``.

    Args:
        bhat: p effect estimates.
        shat: Their standard errors, or an empty array.
        R: The p by p correlation matrix.
        var_y: The variance of the outcome, or None for effects on the standardized scale.
        n: The sample size, a whole number.
        s0: The mixture variances, as multiples of the residual variance.
        w0: The starting mixture weights.
        sigma2_e: The starting residual variance; by default ``var_y``, or 1 without it.
        mu1_init: Starting coefficients; by default zeros.
        tol: The relative change in the coefficients at which the fit stops.
        max_iter: The most iterations.
        z: The z scores; by default ``bhat / shat``.
        update_w0: Whether to estimate the mixture weights.
        update_sigma: Whether to estimate the residual variance.
        compute_ELBO: Whether to compute the evidence lower bound, which is 0 otherwise.
        standardize: Whether to scale ``X'X`` to unit variances first.

    susieR writes the fitted weights into the caller's ``w0``; this package leaves it alone.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: susieR fails by accident on this input, or its result depends on
            something other than the input. With 320 mixture components or more susieR sums
            the ELBO across OpenMP threads, so ``compute_ELBO = True`` is refused there. Also
            on macOS arm64, as for :func:`mr_ash`.
    """
    _refuse_unstable_armadillo()
    outcome = _diagnostic(
        _core.mr_ash_rss(
            _matrix("R", R),
            {
                "bhat": _doubles("bhat", bhat),
                "shat": _doubles("shat", shat),
                "var_y": None if var_y is None else float(var_y),
                "n": float(n),
                "s0": _doubles("s0", s0),
                "w0": _doubles("w0", w0),
                "sigma2_e": None if sigma2_e is None else float(sigma2_e),
                "mu1_init": [] if mu1_init is None else _doubles("mu1_init", mu1_init),
                "tol": float(tol),
                "max_iter": float(max_iter),
                "z": [] if z is None else _doubles("z", z),
                "update_w0": bool(update_w0),
                "update_sigma": bool(update_sigma),
                "compute_elbo": bool(compute_ELBO),
                "standardize": bool(standardize),
            },
        )
    )
    if outcome["hit_max_iter"]:
        print("Max number of iterations reached. Try increasing max_iter.", file=sys.stderr)
    return MrAshRssFit(
        mu1=outcome["mu1"],
        sigma2_1=outcome["sigma2_1"],
        w1=outcome["w1"],
        sigma2_e=outcome["sigma2_e"],
        w0=outcome["w0"],
        ELBO=outcome["ELBO"],
        iter=outcome["iter"],
        varobj=outcome["varobj"],
    )
