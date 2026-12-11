"""SuSiE and SuSiE-RSS fine-mapping: a Rust port of susieR 2.0.0 with bit-identical results.

``susie``, ``susie_ss``, ``susie_rss``, ``susie_rss_lambda``, ``susie_ser``, ``susie_auto`` and
``susie_trendfilter`` take susieR's arguments under susieR's names and return a
:class:`SusieFit`. ``univariate_regression``, ``calc_z``, ``compute_marginal_bhat_shat`` and
``compute_suff_stat`` are susieR's marginal-regression and sufficient-statistics helpers. ``susie_get_posterior_samples``, ``susie_get_cs_attainable`` and
``get_cs_correlation`` read a fit, as do ``coef``, ``predict``, ``susie_get_pip``,
``susie_get_cs``, ``susie_get_posterior_mean``, ``susie_get_posterior_sd``, ``susie_get_lfsr``,
``susie_get_objective``, ``susie_get_niter``, ``susie_get_prior_variance``,
``susie_get_residual_variance`` and ``summary``. ``susie`` and ``susie_auto`` also take a sparse
``X`` (SciPy CSC or CSR, read without importing SciPy).
``susie_post_outcome_configuration`` scores the credible sets of several fits together, with
SuSiEx configuration probabilities or pairwise coloc posteriors, and its ``summary()`` prints
susieR's tables. ``slot_prior_betabinom`` and ``slot_prior_poisson`` make the
``slot_prior`` of a fit. ``estimate_s_rss`` and ``kriging_rss`` are susieR's diagnostics for summary
statistics, and :class:`LD` lets them and the fits share one eigendecomposition of the LD
matrix. ``mr_ash`` and ``mr_ash_rss`` are susieR's adaptive shrinkage regressions, with
``get_full_posterior``, ``univar_order``, ``absolute_order`` and ``path_order``: susieR's dotted
names with underscores. On x86_64 Linux and macOS arm64 every number matches susieR 2.0.0 on
that platform's R 4.5.2 with the reference BLAS, bit for bit, except the ``logLR`` column of
``kriging_rss``, which is statistical: see :func:`kriging_rss` for how closely it agrees. On macOS
arm64 ``mr_ash``, ``mr_ash_rss`` and SuSiE-ash raise ``NotImplementedError``. Other platforms
are not supported yet.

Where Python differs from R:

- Indices count from 0: ``fit.sets.cs``, ``fit.sets.cs_index``, ``fit.null_index`` and the
  effect and variable columns of ``fit.trace``. ``null_index`` is None without a null column.
- susieR's warnings are :class:`SusieWarning`. Its hints go to the ``pysusie`` logger at INFO.
- An R ``stop()`` is a ``ValueError`` with susieR's message. An option the port does not cover
  yet raises ``NotImplementedError``.
- ``seed=k`` stands for ``set.seed(k)`` before the call. It matters only when a credible set
  is larger than ``n_purity``, and for the ``logLR`` column of ``kriging_rss``.
- A fit reads its input arrays in place, without the interpreter lock. Do not write to them
  from another thread until the fit returns.
- ``n_threads`` limits a fit's threads, and :func:`fit_loci` fits independent loci
  concurrently under one budget. Neither changes a result.
- ``susie_rss_lambda`` takes R's ``lambda`` as ``lambda_``, and ``kriging_rss`` returns the
  ``conditional_dist`` table without the plot.
"""

from ._fit import (
    fit_loci,
    susie,
    susie_auto,
    susie_init_coef,
    susie_rss,
    susie_rss_control,
    susie_rss_lambda,
    susie_ser,
    susie_ss,
    susie_trendfilter,
)
from ._getters import (
    SusieSummary,
    coef,
    get_cs_correlation,
    predict,
    print_summary_susie,
    summary,
    susie_get_cs,
    susie_get_cs_attainable,
    susie_get_lfsr,
    susie_get_niter,
    susie_get_objective,
    susie_get_pip,
    susie_get_posterior_mean,
    susie_get_posterior_samples,
    susie_get_posterior_sd,
    susie_get_prior_variance,
    susie_get_residual_variance,
)
from ._ibss import (
    IbssModel,
    PreparedData,
    PreparedSusie,
    PriorHookResult,
    PriorHooks,
    SerStatistics,
    SusieParams,
    block_coordinate_ascent,
    get_objective,
    ibss_finalize,
    ibss_initialize,
    post_loglik_prior_hook,
    pre_loglik_prior_hook,
    susie_workhorse,
)
from ._ld import LD, estimate_s_rss, kriging_rss
from ._mrash import (
    FullPosterior,
    MrAshData,
    MrAshFit,
    MrAshRssFit,
    absolute_order,
    get_full_posterior,
    mr_ash,
    mr_ash_rss,
    path_order,
    univar_order,
)
from ._outcome import (
    ColocSummaryTable,
    ColocTable,
    OutcomeConfiguration,
    OutcomeSummary,
    SusiexConfiguration,
    SusiexSummaryTable,
    susie_post_outcome_configuration,
)
from ._plot import susie_plot, susie_plot_changepoint, susie_plot_iteration
from ._slot_prior import slot_prior_betabinom, slot_prior_poisson
from ._stats import (
    MarginalStats,
    SuffStat,
    UnivariateRegression,
    calc_z,
    compute_marginal_bhat_shat,
    compute_suff_stat,
    is_symmetric_matrix,
    univariate_regression,
)
from ._types import (
    CredibleSets,
    Eigen,
    Kriging,
    Named,
    PosteriorSamples,
    RssControl,
    SlotPrior,
    SusieFit,
    SusieInit,
    SusieInternalError,
)
from ._warnings import SusieWarning

__all__ = [
    "LD",
    "ColocSummaryTable",
    "ColocTable",
    "CredibleSets",
    "Eigen",
    "FullPosterior",
    "IbssModel",
    "Kriging",
    "MarginalStats",
    "MrAshData",
    "MrAshFit",
    "MrAshRssFit",
    "Named",
    "OutcomeConfiguration",
    "OutcomeSummary",
    "PosteriorSamples",
    "PreparedData",
    "PreparedSusie",
    "PriorHookResult",
    "PriorHooks",
    "RssControl",
    "SerStatistics",
    "SlotPrior",
    "SuffStat",
    "SusieFit",
    "SusieInit",
    "SusieInternalError",
    "SusieParams",
    "SusieSummary",
    "SusieWarning",
    "SusiexConfiguration",
    "SusiexSummaryTable",
    "UnivariateRegression",
    "absolute_order",
    "block_coordinate_ascent",
    "calc_z",
    "coef",
    "compute_marginal_bhat_shat",
    "compute_suff_stat",
    "estimate_s_rss",
    "fit_loci",
    "get_cs_correlation",
    "get_full_posterior",
    "get_objective",
    "ibss_finalize",
    "ibss_initialize",
    "is_symmetric_matrix",
    "kriging_rss",
    "mr_ash",
    "mr_ash_rss",
    "path_order",
    "post_loglik_prior_hook",
    "pre_loglik_prior_hook",
    "predict",
    "print_summary_susie",
    "slot_prior_betabinom",
    "slot_prior_poisson",
    "summary",
    "susie",
    "susie_auto",
    "susie_get_cs",
    "susie_get_cs_attainable",
    "susie_get_lfsr",
    "susie_get_niter",
    "susie_get_objective",
    "susie_get_pip",
    "susie_get_posterior_mean",
    "susie_get_posterior_samples",
    "susie_get_posterior_sd",
    "susie_get_prior_variance",
    "susie_get_residual_variance",
    "susie_init_coef",
    "susie_plot",
    "susie_plot_changepoint",
    "susie_plot_iteration",
    "susie_post_outcome_configuration",
    "susie_rss",
    "susie_rss_control",
    "susie_rss_lambda",
    "susie_ser",
    "susie_ss",
    "susie_trendfilter",
    "susie_workhorse",
    "univar_order",
    "univariate_regression",
]
