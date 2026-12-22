"""Pure data classes and exception types of the ``pysusie`` Python package.

Depends only on ``numpy`` so every module (``_codec``, ``_marshal``, ``_ld``, ``_slot_prior``,
``_getters``, ``_fit``) can import these types without circular imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

ReferenceSize = bool | float | Sequence[float] | np.ndarray


class SusieInternalError(RuntimeError):
    """The Rust core panicked. The fit returned nothing; please report the message."""


@dataclass(frozen=True)
class Named:
    """An array with the names R would carry on it.

    ``names`` labels a vector, as R's ``names()``. ``rownames`` and ``colnames`` label a matrix,
    as R's ``dimnames()``. A fit keeps them where susieR does: ``colnames`` of ``X`` label the
    variables of the fit. A pandas ``Series`` or ``DataFrame`` whose labels are all strings is
    read the same way without this wrapper.
    """

    values: Any
    names: Sequence[str] | None = None
    rownames: Sequence[str] | None = None
    colnames: Sequence[str] | None = None


@dataclass(frozen=True)
class RssControl:
    """The advanced options of ``susie_rss``, as susieR's ``susie_rss_control()`` returns them."""

    mismatch_estimator: str = "mle"
    mixture_reference_p: float = 5e-8
    qc_eigen_tol_rel: float = 1e-3
    qc_eigen_tol_abs: float = 0.0
    artifact_threshold: float = 0.1
    sensitivity_threshold: float = 30.0
    r_tol: float = 1e-8
    check_input: bool = False
    check_prior: bool = True


@dataclass(frozen=True, eq=False)
class CredibleSets:
    """The credible sets of a fit, susieR's ``fit$sets``.

    Indices count from 0, where susieR counts from 1.

    Attributes:
        cs: One array of variable indices per credible set, or None when there are none.
        purity: One row per set with the columns named by ``purity_columns``, or None when
            the fit computed no purity.
        cs_index: The effect each set belongs to, or None when there are no sets.
        coverage: The coverage each set reached, or None when there are no sets.
        requested_coverage: The coverage asked for.
        purity_columns: The names of the columns of ``purity``.
    """

    cs: tuple[np.ndarray, ...] | None
    purity: np.ndarray | None
    cs_index: np.ndarray | None
    coverage: np.ndarray | None
    requested_coverage: float
    purity_columns: tuple[str, str, str]

    @property
    def names(self) -> tuple[str, ...]:
        """susieR's names for the sets: ``L1`` for the first effect, ``L2`` for the second."""
        return () if self.cs_index is None else tuple(f"L{i + 1}" for i in self.cs_index.tolist())


@dataclass(frozen=True, eq=False)
class SusieFit:
    """A fitted SuSiE model, with the fields of susieR's ``susie`` object under R's names.

    Matrices have one row per effect and one column per variable, in Fortran order. Arrays are
    read-only. Indices count from 0, where susieR counts from 1.

    Attributes:
        alpha: Posterior inclusion probabilities, per effect and variable.
        mu: Posterior means, given inclusion.
        mu2: Posterior second moments, given inclusion.
        V: Prior variance of each effect.
        KL: Kullback-Leibler divergence of each effect.
        lbf: Log Bayes factor of each effect.
        lbf_variable: Log Bayes factor of each variable in each effect.
        sigma2: Residual variance.
        pi: Prior inclusion weights.
        rv: Each effect's posterior mean of the residual variance, for a fit with
            ``estimate_residual_method="NIG"``; otherwise None. ``V`` is already multiplied
            by it.
        yy_residual: The residual sum of squares without the last effect updated, which
            susieR leaves on a NIG fit of ``susie_ss`` or ``susie_rss``; otherwise None.
        null_index: The column that stands for no effect, or None without ``null_weight``.
        Xr: Fitted values on the standardized scale, for ``susie``; otherwise None.
        XtXr: ``XtX`` times the fitted effects, for ``susie_ss`` and ``susie_rss``; otherwise
            None.
        converged: Whether the fit met its convergence criterion.
        slot_weights: For a fit with ``slot_prior``, each effect's posterior probability of
            being active; otherwise None. ``c_hat`` is the same array under susieR's other
            name, and ``C_hat`` is its sum, the expected number of active effects.
        a_beta: The Beta-Binomial prior's shapes, ``a_beta`` and ``b_beta``, for a fit with
            that prior; otherwise None.
        a_g: The shape ``a_g`` and rate ``b_g`` of the Gamma posterior on the number of active
            effects, for a fit with a Gamma-Poisson prior; otherwise None.
        tau2: The variance of the unmappable effects, for a fit with
            ``unmappable_effects="inf"`` or ``"ash"``; otherwise None.
        theta: The unmappable effects on the standardized scale, one per variable, for a fit
            with ``unmappable_effects="inf"`` or ``"ash"``; otherwise None. ``fitted``,
            ``intercept``, :func:`coef` and :func:`predict` include them.
        omega_var: ``tau2 * D^2 + sigma2`` for each squared singular value ``D^2`` of the
            standardized ``X``, for a ``susie`` fit with ``unmappable_effects="inf"``;
            otherwise None.
        XtOmegay: ``X' Omega^-1 y`` at the last ``tau2`` and ``sigma2``, for a ``susie`` fit
            with ``unmappable_effects="inf"``; otherwise None.
        ash_pi: The mixture weights of the last ``mr.ash`` or ``mr.ash.rss`` fit of ``theta``,
            for a fit with ``unmappable_effects="ash"`` or ``"ash_filter_archived"``. None
            without such a fit: on other fits, and from ``ibss_finalize`` before any update
            has fitted ``theta``.
        lbf_grid: For a fit with ``prior_variance_grid``, one p by K array per effect: the log
            Bayes factor of each variable at each of the K prior variances; otherwise None.
            ``V`` then holds the weighted mean of the grid for every effect that ``prior_tol``
            does not trim.
        convergence_reason: susieR's reason, when the PIP criterion stopped the fit.
        elbo: The objective after each iteration. None from ``ibss_finalize``, which runs no
            iteration.
        niter: Iterations run. None from ``ibss_finalize`` without ``iter``.
        X_column_scale_factors: The scale each variable was divided by, or None for the fit of a
            list of one ``R`` panel, where susieR has no such field.
        intercept: The fitted intercept.
        fitted: Fitted values, for ``susie``; otherwise None.
        sets: The credible sets, or None when the fit skipped their calculation.
        pip: Posterior inclusion probability of each variable.
        z: Univariate z-scores, for :func:`susie_ser` (unadjusted ``z`` or ``bhat / shat``) or
            with ``compute_univariate_zscore``; otherwise None. A p by 1 array when ``y`` was an
            n by 1 array, as in susieR.
        trace: The history ``track_fit`` records, as tables of columns; otherwise None. With
            ``R_finite_diagnostics`` it has a ``diagnosis``, whose ``iteration`` table holds one
            row per sweep of the ``R_mismatch`` trace and whose ``final`` row holds the fit's
            last values, and a ``cs_sensitivity`` table with one row per credible set.
        variable_names: The names of the variables, when the inputs carried them.
        names: The names R keeps on ``pi``, ``X_column_scale_factors``, ``fitted``, ``pip``,
            ``z`` and ``pve_adjustment``, by field, for the fields that have them.
        mismatch: The fields ``R_mismatch`` leaves on susieR's fit, by R's names
            (``lambda_bias``, ``B_corrected``, ``R_finite_B``, ``Q_art``, ``R_mismatch_init`` and
            the rest, and with ``track_fit`` the ``R_mismatch_trace``); otherwise None.
        R_finite_diagnostics: susieR's ``fit$R_finite_diagnostics`` for a ``susie_rss`` fit
            with ``R_finite`` or ``R_mismatch``, by R's names; otherwise None. Its ``ser_model``
            is a dictionary of the one-effect model's fields, with ``sets`` a
            :class:`CredibleSets`. ``SER_fallback`` says whether to report that model in
            place of the fit.
        omega_weights: For ``R`` or ``X`` given as a list of two panels or more, the weight of
            each panel in the reference the fit used; otherwise None.
        single_panel_fits: For a list of panels, the fit to each panel alone, None where that
            fit stopped; otherwise None.
        Z: For a list of one panel, ``alpha * mu * sqrt(n - 1)`` after the last effect update,
            with ``zbar`` its column sums and ``diag_postb2`` the column sums of
            ``alpha * mu2 * (n - 1)``, all weighted by the slot weights; otherwise None.
        null_weight: For :func:`susie_ser`, the prior probability of no effect when nonzero;
            otherwise None.
        pve_adjustment: For :func:`susie_ser` when ``n`` is given, the per-variable PVE
            adjustment applied to ``z``; otherwise None.
    """

    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    V: np.ndarray
    KL: np.ndarray
    lbf: np.ndarray
    lbf_variable: np.ndarray
    sigma2: float
    pi: np.ndarray
    null_index: int | None
    Xr: np.ndarray | None
    XtXr: np.ndarray | None
    converged: bool
    convergence_reason: str | None
    elbo: np.ndarray | None
    niter: int | None
    X_column_scale_factors: np.ndarray | None
    intercept: float
    fitted: np.ndarray | None
    sets: CredibleSets | None
    pip: np.ndarray
    z: np.ndarray | None
    trace: Mapping[str, Any] | None
    variable_names: tuple[str, ...] | None
    names: Mapping[str, tuple[str, ...]]
    mismatch: Mapping[str, Any] | None = None
    R_finite_diagnostics: Mapping[str, Any] | None = None
    rv: np.ndarray | None = None
    yy_residual: float | None = None
    lbf_grid: tuple[np.ndarray, ...] | None = None
    slot_weights: np.ndarray | None = None
    c_hat: np.ndarray | None = None
    C_hat: float | None = None
    a_beta: float | None = None
    b_beta: float | None = None
    a_g: float | None = None
    b_g: float | None = None
    tau2: float | None = None
    theta: np.ndarray | None = None
    omega_var: np.ndarray | None = None
    XtOmegay: np.ndarray | None = None
    ash_pi: np.ndarray | None = None
    omega_weights: np.ndarray | None = None
    single_panel_fits: tuple[SusieFit | None, ...] | None = None
    Z: np.ndarray | None = None
    zbar: np.ndarray | None = None
    diag_postb2: np.ndarray | None = None
    null_weight: float | None = None
    pve_adjustment: np.ndarray | None = None


@dataclass(frozen=True)
class SlotPrior:
    """A prior on how many of a fit's effects are active, as susieR's ``slot_prior`` object.

    Make one with :func:`slot_prior_betabinom` or :func:`slot_prior_poisson` and pass it to a
    fit as ``slot_prior``.

    Attributes:
        family: ``"betabinom"`` or ``"poisson"``.
        a_beta: First shape of the Beta prior on the inclusion probability; None for Poisson.
        b_beta: Its second shape; None for Poisson.
        ab_was_default: Whether neither shape was given, which makes a fit log a hint.
        C: Expected number of active effects under the Gamma-Poisson prior; None for
            Beta-Binomial.
        nu: Its overdispersion; None for Beta-Binomial.
        nu_was_default: Whether ``nu`` was left at 8, which makes a fit log a hint.
        update_schedule: ``"sequential"`` or ``"batch"``. Beta-Binomial is always sequential.
        c_hat_init: The slot activity probabilities a fit starts from, or None.
        skip_threshold_multiplier: The fraction of a signal-free slot's activity below which a
            slot is not updated.

    As in susieR, the constructors store ``c_hat_init`` and ``skip_threshold_multiplier``
    without checking them, numbers and logicals as floats, and a fit reads them.
    """

    family: str
    a_beta: float | None = None
    b_beta: float | None = None
    ab_was_default: bool = False
    C: float | None = None
    nu: float | None = None
    nu_was_default: bool = False
    update_schedule: str = "sequential"
    c_hat_init: tuple[Any, ...] | None = None
    skip_threshold_multiplier: Any = 0.0


@dataclass(frozen=True)
class Eigen:
    """A symmetric eigendecomposition, as R's ``eigen(x, symmetric = TRUE)`` returns it.

    Attributes:
        values: The eigenvalues, largest first.
        vectors: The eigenvectors in Fortran order, column ``k`` belonging to ``values[k]``.
    """

    values: np.ndarray
    vectors: np.ndarray


@dataclass(frozen=True, eq=False)
class SusieInit:
    """A starting point for a fit, the ``model_init`` argument.

    :func:`susie_init_coef` builds one from coefficients. A :class:`SusieFit` is accepted as
    ``model_init`` too; a fit reads these fields of it.

    Attributes:
        alpha: Posterior inclusion probabilities, one row per effect and one column per variable.
        mu: Posterior means, in the same shape.
        mu2: Posterior second moments, in the same shape.
        V: Prior variance of each effect, or None to take it from ``scaled_prior_variance``.
        sigma2: Residual variance, or None. It is read only with ``estimate_residual_variance``.
        pi: Prior inclusion weights, or None. The fit checks their length and does not use them.
        R_finite_diagnostics: The ``R_finite_diagnostics`` of the fit the start came from, or
            None. A fit with ``R_mismatch`` reports its ``ser_model`` and ``R_mismatch_init`` as
            its own, as susieR does, because a fit started from another makes neither.
    """

    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    V: np.ndarray | None = None
    sigma2: float | None = None
    pi: np.ndarray | None = None
    R_finite_diagnostics: Mapping[str, Any] | None = None


@dataclass(frozen=True, eq=False)
class Kriging:
    """The ``conditional_dist`` table of susieR's ``kriging_rss``, one entry per variable.

    susieR also returns a plot, which this package does not draw.

    Attributes:
        z: The z-scores as the test read them: missing values 0, adjusted when ``n`` is given.
        condmean: Each z-score's mean given the others.
        condvar: Its variance given the others.
        z_std_diff: ``(z - condmean) / sqrt(condvar)``.
        logLR: The log likelihood ratio of the sign-flipped z-score against the observed one.
        names: The names of ``z``, when it had any.
    """

    z: np.ndarray
    condmean: np.ndarray
    condvar: np.ndarray
    z_std_diff: np.ndarray
    logLR: np.ndarray
    names: tuple[str, ...] | None

    @property
    def outliers(self) -> np.ndarray:
        """The variables susieR marks as possible allele flips: ``logLR > 2`` and ``|z| > 2``."""
        return np.flatnonzero((self.logLR > 2) & (np.abs(self.z) > 2))


@dataclass(frozen=True, eq=False)
class PosteriorSamples:
    """Draws from the posterior of the effects, susieR's ``susie_get_posterior_samples``.

    Both arrays have one row per variable and one column per draw, in Fortran order. A fit
    with ``null_weight`` has a last row for the null column.

    Attributes:
        b: The sampled effect of each variable, on the scale of the original variables.
        gamma: 1.0 where ``b`` is not zero, 0.0 where it is, and NaN where ``b`` is NaN.
    """

    b: np.ndarray
    gamma: np.ndarray
