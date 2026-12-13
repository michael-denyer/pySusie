# Divergences from susieR 2.0.0

`pySusie` aims for bit-identical outputs against the pinned R 4.5.2 / susieR 2.0.0 oracle on
x86_64 Linux and macOS arm64. This document lists the features and their test coverage, Python
interface differences, platform limits, and inputs the port refuses or handles differently.

## Feature coverage

The [susieR namespace pinned by both oracles](https://github.com/stephenslab/susieR/blob/4134b03dceb0e7c0e1a8885a926781ba4b0d6743/NAMESPACE)
has 55 explicit exports. Python exposes equivalents for all 55, including the S3 methods listed
below. Some have platform, argument, or extension restrictions. The test links identify
representative cases in each feature family across the Python suite and the oracle corpus.

| susieR features | Python API and coverage |
| --- | --- |
| `susie`, `susie_ss`, `susie_rss`, `susie_rss_lambda`, `susie_ser` | Same names. The [oracle corpus](corpus.md#slices) covers individual data, sufficient statistics, LD matrices and factors, multiple panels, LD regularization, and single-effect regression. [Python SER tests](../python/tests/test_susie_ser.py) also cover names, null weights, errors, and getters. |
| `susie_auto`, `susie_trendfilter`, `susie_init_coef`, `susie_rss_control` | Same names. The `wrappers`, `trendfilter`, and `mismatch2-*` slices and [wrapper tests](../python/tests/test_wrappers_and_getters.py) cover fitting, warm starts, and the behavior of forwarded arguments. [Signature and control tests](../python/tests/test_api_signatures.py) check the defaults. |
| `slot_prior_betabinom`, `slot_prior_poisson` | Same names. The `slot` and `slot-sumstats` slices and [prior tests](../python/tests/test_priors_and_nig.py) cover both constructors, update schedules, fitted slot weights, NIG, and mixture priors. The corpus also covers refinement, greedy selection, SuSiE-inf, SuSiE-ash, and archived masking across the fit functions. |
| `univariate_regression`, `calc_z`, `compute_marginal_bhat_shat`, `compute_suff_stat` | Same names. The `univariate` slice and [univariate tests](../python/tests/test_univariate.py) cover dense inputs, residuals, covariates, and `compute_suff_stat` feeding `susie_ss`. [Sparse statistics cases](../oracle/python/cases/sparse-suff-stat.json) compare CSC, CSR, and logical matrices with the oracle. |
| `estimate_s_rss`, `kriging_rss` | Same names. The `diagnostics` and `mismatch2-*` slices and [RSS diagnostic tests](../python/tests/test_rss_diagnostics_and_mismatch.py) cover all `estimate_s_rss` methods, allele flips, and finite-reference and mismatch corrections. `kriging_rss` has the output exception listed below. |
| `susie_get_cs`, `susie_get_cs_attainable`, `get_cs_correlation`, `susie_get_pip`, `susie_get_lfsr`, `susie_get_posterior_mean`, `susie_get_posterior_sd`, `susie_get_posterior_samples`, `susie_get_objective`, `susie_get_niter`, `susie_get_prior_variance`, `susie_get_residual_variance` | Same names. The `cs-*`, `getters`, and `getters2` slices and [getter tests](../python/tests/test_wrappers_and_getters.py) cover credible sets, purity, seeded posterior draws, and the requested fit fields. |
| `coef.susie`, `predict.susie`, `summary.susie`, `print.summary.susie` | `coef(fit)`, `predict(fit, ...)`, `summary(fit)`, and `print_summary_susie(summary(fit))`. The `getters`, `inf-getters`, and `ash-getters` slices compare summaries and predictions. [Printing tests](../python/tests/test_plot_and_print.py) cover credible-set rows and empty output. |
| `mr.ash`, `mr.ash.rss`, `get.full.posterior`, `univar.order`, `absolute.order`, `path.order`, `coef.mr.ash`, `predict.mr.ash` | `mr_ash`, `mr_ash_rss`, `get_full_posterior`, `univar_order`, `absolute_order`, `path_order`, `coef(fit)`, and `predict(fit, ...)`. The `mrash*` slices and [mr.ash tests](../python/tests/test_mrash.py) cover both regressions, effect orders, posterior extraction, and predictions on Linux. [macOS tests](../python/tests/test_armadillo_refusal.py) check the platform refusals. |
| `susie_post_outcome_configuration`, `summary.susie_post_outcome_configuration`, `print.summary.susie_post_outcome_configuration` | `susie_post_outcome_configuration(...)`, `fit.summary(...)`, and `print(fit.summary(...))`. The `outcome*` slices and [outcome tests](../python/tests/test_outcome.py) cover SuSiEx and pairwise coloc, their summary filters, and rendered output. |
| `susie_plot`, `susie_plot_iteration`, `susie_plot_changepoint` | Same names. [Plot tests](../python/tests/test_plot_and_print.py) cover plotted values, credible-set spans, and generated PDF and GIF files. |
| `is_symmetric_matrix`, `block_coordinate_ascent` | Same names. [Matrix tests](../python/tests/test_univariate.py) cover Rfast comparisons and logical input, [sparse tests](../python/tests/test_sparse.py) cover Matrix semantics, and [block ascent tests](../python/tests/test_ibss_exports.py) cover rejection, relative tolerance, and updated data. |
| `ibss_initialize`, `get_objective`, `ibss_finalize`, `susie_workhorse`, `pre_loglik_prior_hook`, `post_loglik_prior_hook` | Same names. [IBSS tests](../python/tests/test_ibss_exports.py) cover prepared inputs, equivalence to the ordinary fits, standalone finalization and tracking, prior update methods, callback ordering, model replacement, and reference results from registered R callbacks. |

The [validation guide](validation.md#the-workflows) distinguishes the full native Linux oracle run,
the hosted macOS wheel tests, and the full macOS oracle run on the locked R installation.

### Unexposed R features

- **Printing.** The registered `print.slot_prior` method has no formatted Python equivalent.
  The prior object exposes its fields directly.
- **Bundled datasets.** Several R package datasets are [used by the oracle](corpus.md#datasets).
  The Python wheel has no `data()` API or bundled R datasets.

## Python and R boundary

- **Plotting and summary output.** The optional `plot` extra supplies Matplotlib and Pillow 13 or newer
  on Python 3.11 and later. Plotting functions return axes or file paths and use Python's zero-based
  indices. `susie_plot_iteration` writes PDF and GIF directly without ImageMagick. Its
  `pos` indices refer to predictors only. A Python trace with a null column stores its
  zero-based `null_index` in `meta`. For older traces, pass the full fit or supply that
  index in the mapping. Plot styling and `print_summary_susie`'s
  spacing follow Python formatting conventions. The printed summary keeps R's one-based labels.
- **Block ascent.** A Python callback takes `(model, data, iteration)` and returns an updated
  model and optional data, convergence flag, and message. Iteration counts start at 1.
- **IBSS extension API.** The constructors return a `PreparedSusie` whose `data` and `params`
  belong to one fit. `ibss_initialize(data, params)` returns an `IbssModel` for
  `get_objective(data, params, model)` and `ibss_finalize(data, params, model)`. A standalone
  finalization uses `None` for its absent ELBO history and its iteration count when `iter` is
  omitted. With `track_fit=True`, it appends its final snapshot to a Python trace mapping.
  `susie_workhorse(data, params, hooks=PriorHooks(pre=..., post=...))` accepts callbacks with a
  zero-based effect index. They can return a different variance and use `model.replace` to
  update `alpha`, `mu`, `mu2`, `V`, `KL`, or `pi`. Python uses explicit callbacks in place of
  R's S3 method registration. Replacing posterior means or probabilities updates fitted
  values automatically. In R, editing another effect also requires the callback to update
  `fitted_without_l`. The current regression keeps its pre-hook statistics in both interfaces.
  Fixed mixture priors bypass both callbacks. Custom hooks support
  Gaussian scalar-prior fits. NIG, SuSiE-inf, greedy `L`, refinement, and finite-reference or
  mismatch corrections require the built-in fit path. Standalone pre-hook optimization also
  excludes SuSiE-inf.
- **Symmetry.** Dense numeric inputs follow Rfast's comparison order, including its leading
  square on a tall matrix. A wide matrix that would cause Rfast to read outside its storage
  raises `NotImplementedError`. Sparse matrices compare implicit zeros and paired missing values.
  Complex inputs raise `TypeError` in Python. R checks those for Hermitian symmetry.
- **Argument names and inputs.** Python spells R's `lambda` as `lambda_` and replaces dots with
  underscores in keywords such as `na.rm`, `beta.init`, and `update.order`. The fit getters use
  `fit` for R's `res`, `model`, or `susie_fit` argument. `path_order` takes the coefficient matrix
  returned by `coef(fit)`, including the intercept row. R extracts that matrix from its fit object.
  `susie_get_cs_attainable` adds a keyword-only `dedup` option, enabled by default as in R.
- **Python fit controls.** `seed` supplies the seed for R-compatible draws and `n_threads` sets
  the thread budget. `fit_loci` runs independent fits under one shared budget. These controls are
  additions to the R interface. `susie_rss` and `susie_rss_lambda` also accept
  [`check_variant_order=True`](python-api.md#checking-variant-order) to reject mismatched
  variant labels. The default keeps susieR's positional matching.
- **`None` vs `missing()`.** Python has no `missing()`. `None` stands for R's `NULL` wherever
  susieR's default is `NULL`, and for an omitted argument where susieR distinguishes missing from
  `NULL`. In `predict()`, `newx=None` returns `fit.fitted` (or coefficients for
  `type="coefficients"`), where susieR's `predict(fit, newx = NULL)` stops. In
  `susie_rss_lambda()`, `lambda_=None` stops with `"susie_rss_lambda() requires lambda."`, where
  R's `lambda = NULL` reaches a later error. A `model_init` field set to `None` is treated as
  omitted, whereas susieR's `NULL` field fails by accident.
- **0-based indexing.** Python exposes 0-based indices for variables and effects (`sets.cs`,
  `sets.cs_index`, `null_index`, `summary()`, `update_order`, `univar_order`, `absolute_order`,
  `path_order`, `cs_indices`, `l1`, `l2`, and `trace` columns). Display labels in outcome tables
  (`L1`) and summary tuple text (`(1,2)`) keep R's 1-based numbering.
- **Array types, shapes, and masks.** NumPy integer and float32 arrays (`X`, `XtX`, `R`) are read
  as float64, whereas R's `is.double()` rejects integer matrices. A float32 `R` or `XtX` is widened
  into a float64 copy at the boundary. Masked NumPy entries cross as `NaN` rather than R's `NA`.
  In `susie_rss_lambda()`, Python reads a pandas `DataFrame` passed as `X` as a matrix, whereas
  R treats a `data.frame` as a list and stops (the Rust core stops as susieR does). Python
  `susie_auto`, `mr_ash`, and `univar_order` reject a 2-D `(n, 1)` column matrix `y` with
  `ValueError` (where susieR accepts one), and `susie_get_posterior_samples` rejects fractional
  `num_samples` (where susieR truncates).
- **Named scalar options.** susieR keeps R names on a named `null_weight`,
  `scaled_prior_variance`, `prior_variance`, or `coverage` on returned `pi`, `V`, or `sets`. The
  port does not carry names on those fields and raises `NotImplementedError` for a named value on
  those options (or on options whose naming behaviour is unverified).
- **`init_only=True`.** `susie`, single-panel `susie_rss`, `susie_rss_lambda`, and
  `susie_trendfilter` return prepared inputs. `susie_ss` adds this Python-only option.
  `susie_auto`, `fit_loci`, and multi-panel RSS lists reject preparation. With MAD enabled,
  the trend wrapper prepares a cold start after validating the MAD estimate. R forwards its
  first preparation result as `model_init`, which fails the later initialization check.
- **Kriging output.** `kriging_rss` returns the `conditional_dist` table. The R plot is omitted.
  With the same `seed`, every column matches susieR, `logLR` included, as described in
  [the corpus](corpus.md). `kriging_rss` raises `NotImplementedError` where irlba takes a branch
  the port does not cover: a NaN or Inf in mixsqp's likelihood matrix, or a random start vector
  with a norm below 3e-13.
- **Verbose output.** SuSiE fits ignore `verbose=True` and emit no progress lines (greedy tables,
  block-ascent lines, `Trying L=`, `mom_unmappable`, or `mr.ash` inner progress). Standalone
  `mr_ash(..., verbose=True)` prints only susieR's termination line, and `mr_ash_rss` prints the
  C++ max-iteration message to stderr. The Rust core prints nothing and returns messages as values.
- **Outcome summary colour.** `print(fit.summary(color="auto"))` enables ANSI colour when
  stdout is a terminal with `TERM != "dumb"` and `NO_COLOR` unset, rather than crayon's
  `has_color()`. Multi-column-width Unicode trait names and unsummarised R printing are not
  reproduced.

## Platforms

- **Supported platforms.** Fits run on x86_64 Linux and macOS arm64 (the two oracle platforms).
  Other targets raise `NotImplementedError`.
- **macOS arm64 Armadillo refusal.** `mr_ash`, `mr_ash_rss`, and `unmappable_effects="ash"` or
  `"ash_filter_archived"` raise `NotImplementedError` on macOS arm64 before computation. On macOS,
  susieR's Armadillo C++ code is compiled with Apple clang against libc++, whose auto-vectorized
  FMA fusion and `std::sort`/RNG behaviour differ from the Linux x86_64 GCC/libstdc++ oracle.
- **macOS arm64 `dgesdd`.** On the clustered 1000 × 1000 matrix `svd/error-dgesdd-cluster-1000`,
  the Linux oracle's LAPACK 3.12.0 `dgesdd` returns an error code while macOS's LAPACK 3.12.1
  converges; each platform matches its own oracle.

## Early validation and argument checks

- **Invalid loop bounds and priors.** `L` in `[0, 1)`, `max_iter` in `(-2, 0)`, and a vector
  `scaled_prior_variance` whose length differs from capped `L` return an `Invalid` error before the
  fit, where R fails later with an unrelated message (`max_iter` at or below `-2` stops with
  `rep()`'s `"invalid 'times' argument"` as in R; see `oracle/probes/negative-max-iter.R`).
  `L_greedy` raises `NotImplementedError` (`Error::Unsupported`) when the step truncates to `0` or
  `L = Inf` reaches `p` predictors and still tries to grow, where susieR loops forever.
- **Non-numeric scalars and matrices.** Inputs where susieR compares a string with a number as a
  string or fails by accident raise `NotImplementedError` (or `TypeError` for string `z` /
  `residual_variance` in `susie_rss_lambda`):
  - `n` that is not a single number or logical (e.g., string, `NULL` in `susie_ss`, empty vector);
  - string `z` under Wald PVE adjustment or with a list of panels;
  - string `R` in `susie_rss` (with `n`, `R_finite`, or `R_mismatch`) or in `susie_rss_lambda` when
    symmetrized, and string `X` in `susie_rss_lambda`;
  - non-2D `R` in `susie_rss` or non-2D `R`/`X` in `susie_rss_lambda` (checked in Python before
    core stops);
  - `model_init` `sigma2` of length other than 1;
  - `susie_rss` with one matrix and `n` given a string `scaled_prior_variance` stops at parameter
    validation instead of R's `"non-numeric argument to binary operator"`;
  - `susie_rss_lambda` with missing `z` on the `R` route stops with `"z is required"`.
- **Matrix and init shapes.** Non-square `XtX` in `susie_ss`, non-square `R` in
  `susie_rss_lambda`, and an empty `model_init$alpha` return `Invalid` before the fit (where susieR
  fails later or starts cold). Python getters reject mismatched `alpha`/`mu`/`mu2` shapes or a
  `slot_weights` length other than `nrow(alpha)`.
- **Duplicate formal arguments.** In Python, passing an argument that `susie_auto` or
  `susie_trendfilter` sets internally raises `TypeError` (where R reports a duplicated formal
  argument).
- **`maf`, `Xty`, and Rust stats helpers.**
  - On `R`, `XtX`, and multi-panel paths, a `maf` filter leaving fewer than two variables, or an
    out-of-bounds `maf` index (including past a short `prior_weights`), returns `Invalid` before
    the fit. On the factor-`X` path of `susie_rss`, `maf` returns `Invalid` only when leaving `0`
    variables (1 variable fits); in `susie_rss_lambda` with factor `X`, `0` variables hits susieR's
    stop and `1` variable raises `NotImplementedError`.
  - A `p × 1` matrix `Xty` is read as an unnamed vector. Low-rank `X` does not carry
    `scaled:center` / `scaled:scale` attributes.
  - In Rust `susie_core::stats`, `univariate_regression` refuses multi-column `y` and `y` with
    `NA` leaving 0 rows (or 1 row with `ncol(X) > 1`), `compute_marginal_bhat_shat` refuses
    `predictor_weights.len() != ncol(X)`, and `compute_suff_stat` omits R names.
- **`model_init` `ser_model`.** A `model_init` whose `R_finite_diagnostics` holds a `ser_model`
  not produced by a fit raises `TypeError`.

## Feature-specific refusals and differences

- **Getters and credible sets.**
  - `susie_get_cs` refuses a `V` whose length differs from `nrow(alpha)` with
    `"V must have one entry per row of alpha"`, where susieR 2.0.0 recycles or pads `V` with `NA`
    and returns `NULL` sets. In `susie_get_cs_attainable`, when at least one effect is attainable,
    a `V` whose length differs from `nrow(alpha)` is forwarded unsubsetted to `susie_get_cs` (and
    refused there unless its length happens to equal the number of attainable effects).
  - On a fit with zero effects and a non-numeric `V`, posterior mean, SD, and PIP return zeros
    where susieR stops with `"subscript out of bounds"`.
  - `get_cs_correlation` returns `None` where susieR returns `NA`.
  - `rbinom` with `2^31 - 1` or more trials (where R switches to `qbinom`) is refused. Special
    function kernels (`gamma`, `lgamma`, `digamma`, `beta`, `lbeta`, `qnorm`) return R's bit
    values without emitting R warnings.
  - `dgesdd_s` refuses matrices whose LAPACK 32-bit `INTEGER` workspace query would overflow
    (from `min(n, p) >= 23170` for tall/wide matrices and `>= 26754` for square matrices).
- **Trend filtering (`susie_trendfilter`).** Rejects `null_weight`, `compute_univariate_zscore`,
  and `na.rm` with missing `y` as invalid input (`ValueError` / `Error::Invalid`), and refuses
  `estimate_residual_method="NIG"`, `prior_variance_grid` at order 0, `unmappable_effects="inf"`,
  and `unmappable_effects="ash"` or `"ash_filter_archived"` (`NotImplementedError` /
  `Error::Unsupported`). On these paths susieR drops `tfmatrix` attributes, decomposes the all-zero
  placeholder matrix, or stops on an accidental NA.
- **NIG residual variance (`estimate_residual_method="NIG"`).** Refuses `null_weight`,
  `prior_variance_grid`, `susie_trendfilter`, multi-panel lists, and `unmappable_effects="inf"` in
  `susie_ss` and `susie_rss`, where susieR fails by accident on an NA or uses a mismatched
  objective. (In `susie()`, `NIG` with `"inf"` stops with susieR's own error.)
- **Mixture prior grid (`prior_variance_grid`).** Refuses `null_weight`, a constant column,
  `susie_trendfilter` at order 0, an infinite grid point, and `estimate_residual_method="NIG"`,
  where susieR fails by accident or returns NaN / inconsistent objectives.
- **Slot priors (`slot_prior_betabinom`, `slot_prior_poisson`).** Refuses negative or missing
  initial weights, a missing or invalid skip multiplier, infinite `a_beta`/`b_beta`/`nu`, a NaN
  skip threshold on iterations past 1 (when `b_beta < 1` with a positive skip multiplier and all
  slots active), and Beta-Binomial updates whose log-odds are NaN. As in susieR, constructors store
  `c_hat_init` and `skip_threshold_multiplier` unchecked (`Fraction`/`Decimal` stored as `float()`);
  a fit ignores `c_hat_init` of length other than `L` and refuses string/complex/list values at
  length `L`, and treats a printable-ASCII `skip_threshold_multiplier` sorting at or before `"0"`
  by C-locale bytes as disabling skipping (refusing other strings, where ICU-locale R sorts some
  punctuation before `"0"`). Passing a non-`SlotPrior` raises `ValueError` naming the Python type.
- **`susie_rss_lambda` with factor `X`.** Refuses a single variable (1-column `X` or `maf`
  leaving 1 variable) and a sparse factor `X`.
- **Sparse `X`.**
  - `compute_suff_stat` accepts dense, CSC, and CSR designs. The result's `Xty` stores the values
    of R's `dgeMatrix` as a NumPy vector. Sparse `y` and triplet matrices are not supported.
  - Refuses `coo` (`dgTMatrix`), one-row matrices, constant non-zero columns whose one-pass
    variance rounds below zero (NaN sd), duplicated CSC indices (`ValueError`), unsupported SciPy
    formats (`bsr`, `dia`, `dok`, `lil` -> `TypeError` pointing to `tocsc()`), sparse `XtX` in
    `susie_ss`, sparse `R` in `susie_rss` / `susie_rss_lambda`, sparse `X` in `mr_ash`,
    `unmappable_effects="inf"`, `"ash"`, or `"ash_filter_archived"` with sparse `X`, sparse factor
    `X` in `susie_rss_lambda`, and sparse `X`/`newx` in `susie_get_cs`, `get_cs_correlation`, and
    `predict`.
- **SuSiE-inf (`unmappable_effects="inf"`).** Refuses low-rank `X` in `susie_rss`, NIG in
  `susie_ss` and `susie_rss` (`susie()` stops with susieR's own error), single variable in
  `susie_ss` or `susie_rss`, `susie_trendfilter`, multi-panel lists, sparse `X`, and fits where
  the moment update leaves both `sigma2 == 0` and `tau2 == 0` with a subsequent iteration that
  estimates the prior variance (when that update is the last iteration or
  `estimate_prior_variance=False`, the port matches susieR bit-for-bit).
- **Multi-panel `susie_rss`.**
  - Refuses `NIG`, `unmappable_effects="inf"`, `unmappable_effects="ash"` or
    `"ash_filter_archived"` with factor `X` panels, short `X` panels (below joint rank) with
    `maf`, `null_weight`, or missing `z`, one short `X` panel with `R_mismatch` and
    `maf`/`null_weight`, one panel with `verbose=True`, an empty list without `L`, and
    `init_only=True`.
  - A port refusal inside a single-panel fit is raised rather than swallowed into `NULL`. Single-
    panel fits all ending in NaN ELBO, or an all-NaN omega objective, are refused.
  - Python validates that each panel element is a matrix before core checks run. Verbose panel
    labels are unnamed (`"reference panel k"`), and `optimize` non-finite warnings in omega line
    search are not emitted.
- **Outcome configuration (`susie_post_outcome_configuration`).**
  - Refuses duplicate trait names under `"susiex"` (`data.frame` crash in R), credible sets with
    NaN/Inf `lbf_variable` or all-zero/NaN `alpha`, SuSiEx over `>= 2^31` tuples, and coloc pairs
    whose H3 log-difference would take the log of a negative number.
  - `mvsusie` and `mfsusie` fits (and their `single_effect_lfsr_cutoff` branches) have no
    counterpart.
- **`mr_ash`, `mr_ash_rss`, and SuSiE-ash (`unmappable_effects="ash"` / `"ash_filter_archived"`).**
  - `mr_ash_rss` with 320 or more mixture components and `compute_ELBO=True` raises
    `NotImplementedError` because Armadillo's OpenMP reduction depends on thread count.
  - `mr_ash_rss` does not mutate the caller's `w0` in place (fitted weights are on the returned
    fit). `tol` accepts only `convtol` and `epstol` keys (`TypeError` on unknown keys).
    `update_order` takes `None`, `"random"`, or 0-based integer indices (`TypeError` on float or
    boolean). Coefficients, orders, and posteriors do not carry R names.
  - Refuses inputs where susieR fails by accident, silently recycles, or returns NaN: invalid
    `update_order`, `max_iter < 1`, mismatched `pi`/`R`/`w0`/`mu1_init`/`beta_init`/`y` lengths,
    missing values, constant `y`, `sigma2 = 0`, standardized constant columns, empty `path_order`,
    `ncol(X) * max_iter >= 2^31` for random order, and any fit holding NaN. Where susieR draws a
    random order before failing, the port advances the process Armadillo RNG by the same draw count
    so subsequent random fits match R.
  - SuSiE-ash additionally refuses `null_weight`, constant columns, sparse `X`,
    `susie_trendfilter`, low-rank `X` in `susie_rss`, `X` panel lists, `n = 2`, and `susie_rss`
    without `n`.
- **Internal diagnostics & `LD`.** `FitContext.passes` (Rust) counts the final IBSS run rather
  than refinement candidates, and counts one extra product under a slot prior to match susieR's
  accounting. A caller-supplied decomposition on `LD` is used by `estimate_s_rss`, `kriging_rss`,
  and `susie_rss` with `R_mismatch`, and not by `susie_rss_lambda`.
