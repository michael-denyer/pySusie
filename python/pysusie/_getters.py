"""The getters that read a fit: ``coef``, ``predict``, ``susie_get_pip``, ``susie_get_cs``,
``susie_get_posterior_mean``, ``susie_get_posterior_sd``, ``susie_get_lfsr``,
``susie_get_objective``, ``susie_get_niter``, ``susie_get_prior_variance``,
``susie_get_residual_variance``, ``summary``, ``susie_get_posterior_samples``,
``susie_get_cs_attainable`` and ``get_cs_correlation``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np

from . import _core
from ._codec import encode_fit
from ._marshal import (
    _bare,
    _diagnostic,
    _fit_of,
    _frozen,
    _newx,
    _one_correlation,
    _seed,
    _vector,
    _whole,
)
from ._mrash import MrAshFit
from ._types import CredibleSets, PosteriorSamples, SusieFit

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._core import ValueOutcome


def _value(outcome: ValueOutcome[NDArray[np.float64]]) -> np.ndarray:
    return _frozen(_diagnostic(outcome, stacklevel=4)["value"])


def coef(fit: SusieFit | MrAshFit) -> np.ndarray:
    """The intercept, then each variable's effect, as susieR's ``coef``.

    For a :class:`SusieFit` the effect of a variable is the sum over effects of ``alpha`` times
    ``mu``, divided by the variable's scale factor. A fit without an intercept (``susie_ss``,
    ``susie_rss``) gives 0 for it, with susieR's hint. An :class:`MrAshFit` returns
    :meth:`MrAshFit.coef`.
    """
    if isinstance(fit, MrAshFit):
        return fit.coef()
    return _value(_core.coef(encode_fit(fit)))


def predict(
    fit: SusieFit | MrAshFit, newx: Any = None, type: str = "response"
) -> np.ndarray | None:
    """Fitted values or coefficients, as susieR's ``predict``.

    Without ``newx`` the response is ``fit.fitted``, which is None for a summary-statistics fit.
    With ``newx`` it is the intercept plus ``newx`` times the effects. ``type="coefficients"``
    returns :func:`coef`, intercept first, and stops when ``newx`` is given, as susieR does.
    ``newx=None`` counts as not given, where susieR stops on an explicit ``newx = NULL``. ``type``
    is matched as R's ``match.arg`` matches it, so ``"coef"`` is ``"coefficients"``. An
    :class:`MrAshFit` fit returns :meth:`MrAshFit.predict`. A 1-D ``newx`` follows R's
    vector-multiplication rules: a vector with one entry per variable predicts one observation.

    Raises:
        ValueError: susieR would stop, with susieR's message.
    """
    if isinstance(fit, MrAshFit):
        return fit.predict(newx, type)
    # R dispatches on the fit's class, then matches type before it reads any field.
    _fit_of(fit)
    kind = _diagnostic(_core.predict_type(type, newx is not None), stacklevel=3)["value"]
    if kind == "coefficients":
        return _value(_core.coef(encode_fit(fit)))
    newx, newx_is_vector = (None, False) if newx is None else _newx(newx)
    fields = encode_fit(fit, fitted=newx is None)
    outcome = _diagnostic(_core.predict(fields, newx, newx_is_vector), stacklevel=3)
    value = outcome["value"]
    return None if value is None else _frozen(value)


def susie_get_posterior_mean(fit: SusieFit, prior_tol: float = 1e-9) -> np.ndarray:
    """The posterior mean of each effect size, as susieR's ``susie_get_posterior_mean``.

    Effects whose prior variance ``V`` is at most ``prior_tol`` are left out. The means are on
    the scale of the original variables.
    """
    return _value(_core.posterior_mean(encode_fit(fit), float(prior_tol)))


def susie_get_posterior_sd(fit: SusieFit, prior_tol: float = 1e-9) -> np.ndarray:
    """The posterior standard deviation of each effect size, as susieR's
    ``susie_get_posterior_sd``. Effects whose ``V`` is at most ``prior_tol`` are left out."""
    return _value(_core.posterior_sd(encode_fit(fit), float(prior_tol)))


def susie_get_pip(fit: SusieFit, prune_by_cs: bool = False, prior_tol: float = 1e-9) -> np.ndarray:
    """Posterior inclusion probabilities, as susieR's ``susie_get_pip``.

    The null column is dropped, and effects whose ``V`` is at most ``prior_tol`` are left out.
    With ``prune_by_cs`` so is every effect without a credible set that carries purity, as
    susieR reads ``sets$cs_index``. A fit with a slot prior scales each effect by its slot
    weight. With no effect left every PIP is 0.
    """
    return _value(_core.pip(encode_fit(fit), bool(prune_by_cs), float(prior_tol)))


def susie_get_cs(
    fit: SusieFit,
    X: Any = None,
    Xcorr: Any = None,
    coverage: float = 0.95,
    min_abs_corr: float | None = 0.5,
    dedup: bool = True,
    squared: bool = False,
    check_symmetric: bool = True,
    n_purity: Any = "auto",
    median_abs_corr: float | None = None,
    cs_extension_corr: float | None = None,
    *,
    seed: int | None = None,
) -> CredibleSets:
    """Credible sets of a fit, as susieR's ``susie_get_cs``.

    Each effect's set holds its most probable variables until their ``alpha`` reaches
    ``coverage``. With ``X`` or ``Xcorr`` a set is kept only when its purity, the smallest
    absolute correlation between its variables, is at least ``min_abs_corr``. Without either
    the sets carry no purity, with susieR's warning.

    Args:
        fit: A fit of any of the fit functions.
        X: An n by p matrix of the variables. Give ``X`` or ``Xcorr``, not both.
        Xcorr: A p by p correlation matrix.
        coverage: The coverage each set must reach.
        min_abs_corr: The purity a set needs to be kept; None turns the test off.
        dedup: Whether to drop a set that repeats an earlier one.
        squared: Whether purity reports squared correlations.
        check_symmetric: Whether to make ``Xcorr`` symmetric first, as susieR does.
        n_purity: How many of a set's variables purity reads from ``X``: ``"auto"`` or a number.
        median_abs_corr: A second purity test, on the median absolute correlation.
        cs_extension_corr: When given, each set gains every variable whose absolute correlation
            with one of its members exceeds it.
        seed: R's ``set.seed()`` value. It matters only when a set has more variables than
            ``n_purity`` and purity reads ``X``. None draws a seed from the operating system.

    Raises:
        ValueError: susieR would stop, with susieR's message.
    """
    return _susie_get_cs(
        fit,
        X,
        Xcorr,
        coverage,
        min_abs_corr,
        dedup,
        squared,
        check_symmetric,
        n_purity,
        median_abs_corr,
        cs_extension_corr,
        seed=seed,
        state=None,
    )


def _susie_get_cs(
    fit: SusieFit,
    X: Any = None,
    Xcorr: Any = None,
    coverage: float = 0.95,
    min_abs_corr: float | None = 0.5,
    dedup: bool = True,
    squared: bool = False,
    check_symmetric: bool = True,
    n_purity: Any = "auto",
    median_abs_corr: float | None = None,
    cs_extension_corr: float | None = None,
    *,
    seed: int | None,
    state: list[int] | None,
) -> CredibleSets:
    """:func:`susie_get_cs`, whose draws continue ``state``, a generator state, when given."""
    args = {
        "coverage": float(coverage),
        "min_abs_corr": _bare("min_abs_corr", min_abs_corr),
        "dedup": bool(dedup),
        "squared": bool(squared),
        "check_symmetric": bool(check_symmetric),
        "n_purity": _bare("n_purity", n_purity),
        "median_abs_corr": _bare("median_abs_corr", median_abs_corr),
        "cs_extension_corr": _bare("cs_extension_corr", cs_extension_corr),
    }
    # susieR stops on X given with Xcorr before it reads the fit.
    corr = _one_correlation(X, Xcorr)
    outcome = _diagnostic(
        _core.cs(
            encode_fit(fit),
            corr,
            args,
            _seed(seed),
            None if state is None else list(state),
        ),
        stacklevel=4,
    )
    return outcome["sets"]


def susie_get_lfsr(fit: SusieFit) -> np.ndarray:
    """The local false sign rate of each effect, as susieR's ``susie_get_lfsr``.

    One minus the alpha-weighted probability that each variable's effect has the sign of its
    posterior mean, from ``pnorm(0, mu, sqrt(mu2 - mu^2))``; a variable with ``mu`` and ``mu2``
    both 0 counts as having no sign.
    """
    return _value(_core.lfsr(encode_fit(fit)))


def susie_get_objective(
    fit: SusieFit, last_only: bool = True, warning_tol: float = 1e-6
) -> float | np.ndarray | None:
    """The objective (ELBO), as susieR's ``susie_get_objective``: the last value, or every
    iteration's with ``last_only=False``. Warns "Objective is decreasing" when any step falls by
    more than ``warning_tol``. None for a fit without an objective history, as from
    ``ibss_finalize``, where susieR returns NULL.

    Raises:
        ValueError: A comparison with the warning tolerance is missing and no comparison
            shows a decrease, where susieR stops with "missing value where TRUE/FALSE needed".
    """
    history = _fit_of(fit).elbo
    if history is None:
        return None
    elbo, _ = _vector("elbo", history)
    value = _value(_core.objective(elbo, bool(last_only), float(warning_tol)))
    return float(value[0]) if last_only and value.size == 1 else value


def susie_get_niter(fit: SusieFit) -> int | None:
    """The number of iterations the fit ran, as susieR's ``susie_get_niter``.

    None for a fit from ``ibss_finalize`` without ``iter``, where susieR returns NA.
    """
    return None if fit.niter is None else int(fit.niter)


def susie_get_prior_variance(fit: SusieFit) -> np.ndarray | None:
    """The prior variance of each effect, as susieR's ``susie_get_prior_variance``."""
    return fit.V


def susie_get_residual_variance(fit: SusieFit) -> float:
    """The residual variance, as susieR's ``susie_get_residual_variance``."""
    return float(fit.sigma2)


@dataclass(frozen=True)
class SusieSummary:
    """``summary(fit)``, as susieR's ``summary.susie`` returns it, with indices from 0.

    ``vars`` has one row per variable, the null column left out: ``variable``,
    ``variable_prob`` (its PIP) and ``cs``, the effect of the last credible set that holds it,
    or -1. With credible sets the rows are in decreasing order of PIP. ``cs`` has one row per
    set: ``cs`` (its effect), ``cs_log10bf``, ``cs_avg_r2`` and ``cs_min_r2`` (the squared mean
    and minimum absolute correlations) and ``variable``, its variables; it is None without
    sets. Each table maps a column name to an array. Use :func:`print_summary_susie` to
    display the variables assigned to sets and the set summaries.
    """

    vars: dict[str, np.ndarray]
    cs: dict[str, Any] | None


def summary(fit: SusieFit) -> SusieSummary:
    """Summarize a fit's variables and credible sets, as susieR's ``summary.susie``.

    A fit without credible sets gives ``cs = None``.

    Raises:
        ValueError: susieR's "replacement has length zero", where susieR stops: a credible set
            without purity, or one whose purity is squared.
    """
    outcome = _diagnostic(_core.summary(encode_fit(fit)), stacklevel=3)
    rows = outcome["vars"]
    vars_ = {
        "variable": _frozen(np.array([r[0] for r in rows], dtype=np.int64)),
        "variable_prob": _frozen(np.array([r[1] for r in rows], dtype=np.float64)),
        "cs": _frozen(np.array([-1 if r[2] is None else r[2] for r in rows], dtype=np.int64)),
    }
    sets = outcome["cs"]
    cs = None
    if sets is not None:
        cs = {
            "cs": _frozen(np.array([r[0] for r in sets], dtype=np.int64)),
            "cs_log10bf": _frozen(np.array([r[1] for r in sets], dtype=np.float64)),
            "cs_avg_r2": _frozen(np.array([r[2] for r in sets], dtype=np.float64)),
            "cs_min_r2": _frozen(np.array([r[3] for r in sets], dtype=np.float64)),
            "variable": tuple(_frozen(np.array(r[4], dtype=np.int64)) for r in sets),
        }
    return SusieSummary(vars=vars_, cs=cs)


def _format_summary_table(columns: Mapping[str, Iterable[Any]]) -> str:
    cells = [[name, *map(str, values)] for name, values in columns.items()]
    widths = [max(map(len, column)) for column in cells]
    return "\n".join(
        " ".join(value.rjust(width) for value, width in zip(row, widths, strict=True))
        for row in zip(*cells, strict=True)
    )


def print_summary_susie(x: SusieSummary, *, file: TextIO | None = None) -> None:
    """Print the two credible-set tables of ``summary(fit)`` using R's one-based display labels."""
    if not isinstance(x, SusieSummary):
        raise TypeError("x must be a SusieSummary")
    selected = x.vars["cs"] >= 0
    variables = _format_summary_table(
        {
            "variable": x.vars["variable"][selected] + 1,
            "variable_prob": [f"{p:.7g}" for p in x.vars["variable_prob"][selected]],
            "cs": x.vars["cs"][selected] + 1,
        }
    )
    if not selected.any():
        variables += "\n<0 rows> (or 0-length row.names)"
    sets = "NULL"
    if x.cs is not None:
        sets = _format_summary_table(
            {
                "cs": x.cs["cs"] + 1,
                "cs_log10bf": [f"{v:.7g}" for v in x.cs["cs_log10bf"]],
                "cs_avg_r2": [f"{v:.7g}" for v in x.cs["cs_avg_r2"]],
                "cs_min_r2": [f"{v:.7g}" for v in x.cs["cs_min_r2"]],
                "variable": [",".join(str(i + 1) for i in group) for group in x.cs["variable"]],
            }
        )
    print(
        f"\nVariables in credible sets:\n\n{variables}\n\nCredible sets summary:\n\n{sets}",
        file=file,
    )


def _posterior_samples(
    fit: SusieFit, num_samples: Any, seed: Any, state: Sequence[int] | None, *, stacklevel: int
) -> tuple[PosteriorSamples, list[int]]:
    """The draws and the generator's state after them. ``state`` continues an earlier stream."""
    outcome = _diagnostic(
        _core.posterior_samples(
            encode_fit(fit),
            _whole("num_samples", num_samples, 0),
            _seed(seed),
            None if state is None else list(state),
        ),
        stacklevel=stacklevel,
    )
    samples = PosteriorSamples(b=_frozen(outcome["b"]), gamma=_frozen(outcome["gamma"]))
    return samples, outcome["seed_after"]


def susie_get_posterior_samples(
    fit: SusieFit, num_samples: int, *, seed: int | None = None
) -> PosteriorSamples:
    """Draw from the posterior of the effects, as susieR's ``susie_get_posterior_samples``.

    Each draw picks one variable for every effect by the effect's ``alpha`` and an effect size
    from that variable's posterior. Effects whose prior variance is at most 1e-9 are left out.
    With the same seed the draws match susieR's after ``set.seed(seed)``, bit for bit.

    Args:
        fit: A fit of any of the fit functions.
        num_samples: How many draws to make, a whole number. susieR truncates a fraction;
            this function refuses one.
        seed: R's ``set.seed()`` value. None draws a seed from the operating system.

    Raises:
        ValueError: susieR would stop, with susieR's message. It stops on ``num_samples=0``.
    """
    samples, _ = _posterior_samples(_fit_of(fit), num_samples, seed, None, stacklevel=4)
    return samples


def susie_get_cs_attainable(
    fit: SusieFit, coverage: float = 0.95, ethres: float | None = None, *, dedup: bool = True
) -> CredibleSets:
    """Credible sets filtered by attainable coverage, as susieR's ``susie_get_cs_attainable``.

    It is susieR's fallback when no LD reference is at hand for the purity filter. An effect
    keeps its set when the ``alpha`` it holds on the variables where it has the largest
    ``alpha`` of any effect sums to more than ``coverage``, and the entropy of that part is
    below ``log(ethres)``. The sets carry no purity. When at least one effect passes,
    susieR's warning that purity filtering is skipped is raised.

    Args:
        fit: A fit of any of the fit functions.
        coverage: The coverage each set must reach.
        ethres: The entropy threshold as a number of variables. None is ``max(100, 0.1 p)``.
        dedup: Whether to drop a set that repeats an earlier one.

    Raises:
        ValueError: susieR would stop, with susieR's message.
    """
    outcome = _diagnostic(
        _core.cs_attainable(
            encode_fit(fit),
            float(coverage),
            None if ethres is None else float(ethres),
            bool(dedup),
        )
    )
    return outcome["sets"]


def get_cs_correlation(
    fit: SusieFit,
    X: Any = None,
    Xcorr: Any = None,
    max: bool = False,  # susieR's argument name
) -> np.ndarray | float | None:
    """Correlations between credible sets, as susieR's ``get_cs_correlation``.

    Each set stands for its variable of largest PIP. The correlations come from ``X``, or are
    read from ``Xcorr``. An ``Xcorr`` that is not symmetric is averaged with its transpose,
    with susieR's warning.

    Args:
        fit: A fit with credible sets.
        X: An n by p matrix of the variables.
        Xcorr: A p by p correlation matrix. Give ``X`` or ``Xcorr``, not both.
        max: Whether to return only the largest absolute correlation between two sets.

    Returns:
        A matrix with one row and column per set, in the order of ``fit.sets.cs``; or with
        ``max=True`` one number. None when the fit has fewer than two sets, where susieR
        returns NA.

    Raises:
        ValueError: susieR would stop, with susieR's message.
    """
    fit = _fit_of(fit)
    cs = None if fit.sets is None else fit.sets.cs
    if cs is None or len(cs) == 1:
        return None
    corr = _one_correlation(X, Xcorr)
    outcome = _diagnostic(_core.cs_correlation(encode_fit(fit), corr, bool(max)))
    if outcome["kind"] == "na":
        return None
    return outcome["value"] if outcome["kind"] == "max" else _frozen(outcome["value"])
