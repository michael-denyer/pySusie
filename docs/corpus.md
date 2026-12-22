# The golden corpus

The corpus is the set of golden cases the Rust port is checked against. Each case is one call into
susieR on the pinned oracle, recorded in [golden format v1](golden-format.md). The corpus is
generated, never committed. [`oracle/corpus-lock/`](../oracle/corpus-lock/) holds the SHA-256 of
every generated file, one lock per slice, and [`oracle/corpus.lock`](../oracle/corpus.lock) names
the oracle hash and each slice's case count, file count and lock hash. Per-slice files keep every
committed lock under the repository's 1 MiB file limit. [`oracle/oracle.lock`](../oracle/oracle.lock)
pins the oracle that generated them.

## Reproduce everything with one command

```bash
tools/reproduce.sh
```

The script runs these steps in order and exits non-zero at the first failure:

1. Build `susie-oracle:dev` from [`oracle/Dockerfile`](../oracle/Dockerfile). With a warm build
   cache this keeps the existing image ID, which the script prints before and after.
2. Check the running image against `oracle/oracle.lock` with `oracle/manifest.R`.
3. Rerun the x87 and reference-BLAS kernel probe.
4. Regenerate the committed fixture `tests/fixtures/golden/example-rss` and compare it byte for byte.
5. Generate all four corpus slice groups (`m1`, `m2a`, `m2b`, `m3`) and compare `oracle/corpus.lock`
   and every per-slice lock under `oracle/corpus-lock/`.

It leaves the corpus in a temporary directory and prints the path. It needs Docker. On Apple
Silicon the oracle runs under Rosetta, which is useful for development but never a verdict.
Verdicts run on native x86_64.

## Generate slices

```bash
oracle/run.sh oracle/gen_corpus.R m1
```

This writes `out/corpus/<slice>/<case-id>/`, `out/corpus-lock/<slice>.lock`, `out/corpus.lock`
and `out/corpus-timing.tsv`. `m1`, `m2a`, `m2b`, and `m3` select the four slice groups (`m1` for
core fits and getters, `m2a` for refinement/wrappers/trend filtering, `m2b` for eigen/LD-mismatch
and `susie_rss_lambda`, and `m3` for extended priors, sparse, multi-panel, SuSiE-inf/ash, and
`mr.ash`). A group's slices are its case files: each directory `oracle/cases/<slice>/` is an `m1`
slice, and each `oracle/cases/<group>/<slice>.json` a slice of that group. Pass `m1 m2a m2b m3`
to generate everything the committed locks cover, in the order `oracle/corpus.lock` lists them:
group by group, each group's slices sorted bytewise. Pass one or more slice names instead to
generate only those slices; `out/corpus.lock` then lists only those slices. Remove `out/corpus`
first when cases were deleted, because `oracle/run.sh` copies new files over old ones. To check
one slice against the committed lock:

```bash
oracle/run.sh oracle/gen_corpus.R ind-priors
diff oracle/corpus-lock/ind-priors.lock out/corpus-lock/ind-priors.lock
```

`gen_corpus.R` refuses to generate anything when the oracle differs from `oracle/oracle.lock`.

Every container that `oracle/run.sh` and the probe step of `tools/reproduce.sh` start is capped at
`--memory "${SUSIE_ORACLE_MEMORY:-1500m}"`. Both scripts exit with the container's status, so an
exit status of 137 means the container was OOM-killed. Rerun that job on its own, with no other
container running, at a higher cap:

```bash
SUSIE_ORACLE_MEMORY=3g oracle/run.sh oracle/gen_corpus.R ind-priors
```

## The oracle lock

`oracle/manifest.R` prints the oracle's identity and fails when any checked line differs from
`oracle/oracle.lock`. The checked lines are the R version, platform, OS, `sizeof(long double)`,
glibc, BLAS and LAPACK paths and version, RNG kind, the C, C++ and Fortran flags, the p3m snapshot
URL from `Rprofile.site`, the susieR commit, the version of every package on susieR's dependency
path plus `jsonlite`, and the SHA-256 of `libR.so`, R's LAPACK module `modules/lapack.so`, the
BLAS and LAPACK libraries, every package shared library loaded with those packages, and every
system library they link, `libm` and the dynamic loader included. The last line, `oracle_hash`, is the SHA-256 of the lines above it.
[`oracle/R/identity.R`](../oracle/R/identity.R) builds the list.

Lines that start with `#` are provenance and are not checked. They hold the image ID that
`oracle/run.sh` reads on the host and passes in as `SUSIE_ORACLE_IMAGE_ID`, and the CPU features
that select glibc `libm` code paths (`fma`, `avx2`, `avx512f` and others). A cold rebuild gives a
new image ID even when every checked line is unchanged, and GitHub runners differ in CPU features,
so both are recorded but never compared. `corpus.lock` carries the same two provenance lines for
the host that generated the corpus.

When the oracle changes on purpose, regenerate the lock and commit it with the change:

```bash
oracle/run.sh oracle/manifest.R --write
cp out/oracle.lock oracle/oracle.lock
```

Every corpus case manifest records the same value as `oracle.oracle_hash`, and `corpus.lock` names
it on its `oracle_hash` line. A corpus is current when that line matches the last line
`oracle/manifest.R` prints.

## The macOS arm64 oracle

The macOS oracle is CRAN's R 4.5.2 for arm64 with its reference BLAS. `oracle/macos/run.sh
<script.R> [args]` runs a script against it as `oracle/run.sh` does against the image, with the
corpus under `$SUSIE_ORACLE_OUT`, so `oracle/macos/run.sh oracle/gen_corpus.R m1 m2a m2b m3`
generates every slice. [`oracle/macos/identity.R`](../oracle/macos/identity.R) replaces the Linux
identity: its lock, `oracle/macos/oracle.lock`, checks the macOS version, the compiler of R's
`libRlapack` and the local clang that built susieR, and binds the reference BLAS by its SHA-256.
Its provenance lines name the package versions that differ from the Linux lock and the R source
tarball that `crates/susie-lapack/fortran-macos` comes from.

The macOS corpus is not committed. Its outputs differ from the Linux oracle's wherever the two
platforms round differently, and `oracle/macos/lanes.sh` compares the port with it rather than
with the committed fixtures. One case has another outcome there: `svd/error-dgesdd-cluster-1000`,
where the Linux oracle's `dgesdd` stops R with an error code and the macOS one converges.
`oracle/macos/identity.R` overrides its expected outcome, and
`oracle/macos/corpus-lock/svd.lock` locks the macOS svd slice.

## Slices

`m1` generates 354 cases in 20 slices, 14,129 files and 660 MB in total. The seconds are one
run of `tools/reproduce.sh` from a fresh clone, under Rosetta on a loaded Apple Silicon host (load
average about 29 on 18 cores, 295 s wall for the whole script), so they show relative cost only.
Errors are cases whose recorded output is an R error.

| Slice | Cases | Errors | Files | Size | Seconds | What it covers |
|---|---|---|---|---|---|---|
| `ctor-individual` | 21 | 0 | 780 | 149 MB | 8 | individual_data_constructor through susie(init_only = TRUE) |
| `ctor-ss` | 8 | 0 | 310 | 36 MB | 2 | sufficient_stats_constructor on compute_suff_stat output and shipped XtX |
| `ctor-rss` | 7 | 0 | 324 | 82 MB | 42 | summary_stats_constructor through susie_rss(init_only = TRUE) |
| `ind-datasets` | 5 | 0 | 153 | 25 MB | 19 | susie() with defaults on every shipped individual-level dataset |
| `ind-priors` | 80 | 0 | 2491 | 5 MB | 24 | every prior-variance method on simulate_regression seeds 1 to 20 |
| `ind-options` | 26 | 0 | 846 | 41 MB | 12 | susie() options on a simulate_regression draw and on N3finemapping |
| `ind-trace` | 8 | 0 | 3647 | 15 MB | 5 | susie() with a trace record after every single_effect_update() |
| `ind-edge` | 19 | 8 | 376 | 6 MB | 3 | susie() on degenerate shapes, non-convergence and invalid input |
| `ss-datasets` | 9 | 0 | 295 | 44 MB | 7 | susie_ss() on FinemappingConvergence, its 1k version, and N3 through compute_suff_stat |
| `ss-options` | 13 | 1 | 384 | 5 MB | 8 | susie_ss() options on FinemappingConvergence and a simulate_regression draw |
| `rss-datasets` | 5 | 0 | 144 | 34 MB | 34 | susie_rss() on N3 and N2 z with cor(X), SummaryConsistency and SummaryConsistency1k |
| `rss-inputs` | 8 | 0 | 244 | 51 MB | 5 | susie_rss() input forms: z with and without n, bhat and shat, var_y, z_method, named z |
| `rss-options` | 13 | 0 | 386 | 6 MB | 5 | susie_rss() options on SummaryConsistency |
| `rss-errors` | 10 | 8 | 101 | 26 MB | 3 | susie_rss() on invalid or inconsistent input; errors are recorded as the output |
| `rss-lowrank` | 5 | 0 | 164 | 23 MB | 4 | susie_rss() with the low-rank X panel in place of R: N3 z with its 574 by 1001 X, and with 200 of its rows |
| `univariate` | 16 | 1 | 115 | 32 MB | 3 | univariate_regression, calc_z, compute_marginal_bhat_shat, compute_suff_stat |
| `ser` | 12 | 1 | 252 | <1 MB | 1 | susie_ser() from z, from bhat and shat, with n and var_y |
| `cs-matrix` | 17 | 0 | 622 | 53 MB | 12 | susie_get_cs() over coverage, purity thresholds, and X, Xcorr or neither |
| `cs-sampled` | 50 | 0 | 1850 | 21 MB | 18 | susie_get_cs() with n_purity below the credible-set size, so get_purity() samples; set.seed 1 to 50 |
| `getters` | 22 | 0 | 645 | 6 MB | 16 | PIP, posterior, lfsr, objective and variance getters, coef, predict and summary |

`m2a` generates 88 cases in 3 slices, 5,735 files and 50 MB. Their case files share one
directory, `oracle/cases/m2a/<slice>.json`. The seconds are one run under Rosetta beside the
`m1` slices.

| Slice | Cases | Errors | Files | Size | Seconds | What it covers |
|---|---|---|---|---|---|---|
| `refine` | 20 | 0 | 2670 | 22 MB | 36 | `refine = TRUE`: the susie_refine vignette, FinemappingConvergence1k, and decoy designs where a candidate is accepted and `get_purity()` samples |
| `wrappers` | 45 | 14 | 1489 | 20 MB | 155 | `susie_auto`, `L_greedy`, `model_init`, `s_init` and `susie_init_coef` |
| `trendfilter` | 23 | 1 | 1576 | 8 MB | 61 | `susie_trendfilter()` at orders 0 to 2, the MAD start, and the options passed on to `susie()` |

`m2b` generates 184 cases in 4 slices, 5,081 files and 182 MB. Their case files are
`oracle/cases/m2b/<slice>.json`. The seconds are one run under Rosetta beside the other slices.

| Slice | Cases | Errors | Files | Size | Seconds | What it covers |
|---|---|---|---|---|---|---|
| `eigen-gate` | 35 | 2 | 171 | 90 MB | 35 | `eigen(x, symmetric = TRUE)`: the rss_mismatch_cases and SummaryConsistency matrices, p up to 1001, rank-deficient, ill-conditioned, clustered and repeated eigenvalues, and matrices whose upper triangle is never read |
| `rss-lambda` | 57 | 8 | 1647 | 22 MB | 70 | `susie_rss_lambda()`: a fixed `lambda`, `lambda = "estimate"`, the residual variance estimated by `optimize` after each iteration, `lambda = 0` beside the same `susie_rss()` call, and traced fits |
| `diagnostics` | 42 | 4 | 300 | 47 MB | 7 | `estimate_s_rss()` by its three methods and the `conditional_dist` table of `kriging_rss()`, on SummaryConsistency with its flipped allele, the allele flipped back, and rss_mismatch_cases |
| `mismatch` | 50 | 6 | 2963 | 23 MB | 18 | `susie_rss()` with `R_finite`, every `R_mismatch` method and `check_input` on rss_mismatch_cases, and `susie_ss()` with `check_input` |

A kriging case records the `conditional_dist` data frame alone, through the oracle's
`kriging_conditional_dist()`, because the plot `kriging_rss()` also returns is not ported. Its
`logLR` column depends on mixture weights that mixsqp fits on a truncated SVD, which irlba
starts from random numbers, so the oracle's own values move with the seed. The port runs
mixsqp 0.3-54 and irlba 2.3.7 from R's random stream, seeded with the case's `seed`, and every
column, `logLR` included, is compared bit for bit.

The `refine` slice pins the order of `sample()` draws across candidate fits. In
`decoy-s11-sampled`, `decoy-s01-sampled`, `decoy-s14-sampled-L10` and `decoy-s11-seed2`,
refinement accepts a candidate whose two credible sets are larger than `n_purity`, and every
candidate fit before it has drawn from the same stream. `decoy-s14-null-weight` pins that an
accepted candidate reports `null_index` 0 and a PIP for the null column, because `run_refine`
refits without the null index. `decoy-s11-track` pins that an accepted candidate carries no
`trace`. A traced case numbers its iterations across every fit inside the call, because the
tracer's counter steps at each update of effect 1.

Three recorded errors pin down subtle susieR behaviours. `ind-edge/n-purity-all` shows that
`n_purity = "all"` is an error in susieR 2.0.0 (`n_purity must be "auto" or a number`). `n_purity = 0` uses every member, which matches `"auto"`
unless a set is larger than the automatic cap of at least 500 members, so no case uses it.
`univariate/small-suff-stat` shows that `compute_suff_stat` rejects `data_small`'s shipped
one-column matrix `y`. `rss-errors/z-na` shows that susieR sets an NA in `z` to 0 and, on
SummaryConsistency, then stops with the check_prior error; `z-na-check-prior-off` records the same
input with that check off.

An option case is useful only when it changes the output. Each option case's output and messages
differ from the default call on the same data, with two deliberate exceptions.
`ind-options/sim-resid-mle` equals `sim-default`, because susieR uses `estimate_residual_method`
only with `unmappable_effects` (`R/individual_data_methods.R:403`), so the case pins that `"MLE"`
is accepted and changes nothing. `ind-edge/p1-L5` equals `p1`, because L is capped at p. Other
cases with equal outputs are equal on purpose: z against bhat and shat, `coef` against
`predict(type = "coefficients")`, and a traced case against its untraced twin, whose trace
records differ.

Sixteen of the 20 `refine` cases differ from the same call with `refine = FALSE`. Four equal it on
purpose: `sim01-no-improvement` (no candidate beats the fit), `noise-no-sets` (no credible set, so
refinement never starts), `decoy-s11-all-zero-break` (the one set holds every variable with
prior weight, so no candidate is fitted) and `decoy-s01-trace`, whose trace records the candidate
fits that were tried and rejected.

The `kernels-*` slices are generated separately by `oracle/kernels/gen_kernels.R` (invoked via
`oracle/kernels/gen.sh`) and are not generated here.

`m3` generates 2,123 cases in 52 slices, 140,774 files and 1,027 MB, stored in
`oracle/cases/m3/<slice>.json`. The seconds are one run of each slice under Rosetta.

| Slice | Cases | Errors | Files | Size | Seconds | What it covers |
|---|---|---|---|---|---|---|
| `gamma-kernels` | 8 | 0 | 26 | 0.7 MB | 1 | R's `gamma`, `lgamma`, `digamma`, `beta` and `lbeta` on grids of 5,300 to 7,200 arguments that cross every branch point of their C sources, with negative non-integers |
| `nig` | 92 | 10 | 5777 | 85 MB | 73 | `estimate_residual_method = "NIG"` in `susie`, `susie_ss` and `susie_rss`: the small_sample vignette, `alpha0` and `beta0`, every override susieR applies, sample sizes on both sides of 342 where `beta()` changes method, `refine`, `L_greedy`, `model_init` and `susie_auto`, the errors susieR raises, and a constant column, on which susieR stops at an NA |
| `rng-kernels` | 31 | 0 | 172 | 1.8 MB | 1 | R's `qnorm` on grids over every branch of `qnorm5`, both tails and the log scale, and `rnorm`, `rbinom` and `rmultinom` draws with the generator's state after them |
| `getters2` | 62 | 5 | 1092 | 23 MB | 8 | `susie_get_posterior_samples` with the generator's state after it, `susie_get_cs_attainable`, `get_cs_correlation`, and `cs_extension_corr` in `susie`, `susie_ss`, `susie_rss`, `susie_rss_lambda`, `susie_trendfilter` and `susie_get_cs`, and under `R_finite` and `R_mismatch` |
| `mixture` | 149 | 24 | 7695 | 28 MB | 45 | `prior_variance_grid` and `mixture_weights` in `susie`, `susie_ss`, `susie_rss` and `susie_rss_lambda`: grids of 1 to 19 points, zero weights, the options a grid overrides, what `resolve_mixture_prior` stops on, `refine`, `L_greedy`, `model_init`, `susie_auto` and `susie_trendfilter`, `R_finite` and `R_mismatch`, and the z scores of a fit whose `y` is a one-column matrix |
| `slot` | 186 | 14 | 9173 | 49 MB | 32 | `slot_prior_betabinom` and `slot_prior_poisson` as objects and in `susie`: both families and both update schedules, `c_hat_init`, the skip threshold, the hints for a default prior, the NIG method, a grid, `null_weight`, `refine`, `L_greedy`, `model_init`, `susie_auto` and `susie_trendfilter`, and `coef`, `predict`, `susie_get_pip` and the posterior mean and sd getters on a fit with slot weights |
| `slot-sumstats` | 92 | 1 | 6186 | 38 MB | 36 | the slot priors in `susie_ss`, `susie_rss` and `susie_rss_lambda`: both families and schedules, the skip threshold, the NIG method, a grid, `refine`, `L_greedy`, `model_init`, and `R_finite` and `R_mismatch` |
| `spearman` | 21 | 0 | 294 | 2 MB | 2 | R's `cor(method = "spearman")` with the ranks, mean, median, maximum and standard deviation of each vector, as one row of the `R_mismatch` trace reads them: 2 to 5,000 values, ties of every kind, constant vectors, monotone pairs, and scales from 1e-300 to 1e150 |
| `mismatch2` | 45 | 12 | 6414 | 33 MB | 22 | `susie_rss()` with `control$mixture_reference_p` from 5e-324 to 1 and the values susieR rejects, and with the residual variance estimated under inflation; `susie_rss_lambda()` with a negative diagonal of `R` |
| `mismatch2-cycle` | 14 | 1 | 4010 | 19 MB | 5 | `susie_rss()` with `R_mismatch` on fits whose alpha cycles, where susieR averages alpha over the cycle and the change in `lambda_bias` asks for another sweep, with a fixed and an estimated residual variance, a slot prior, the NIG method and `L_greedy` |
| `mismatch2-track` | 24 | 0 | 6753 | 34 MB | 22 | `track_fit` under each `R_mismatch` mode on the four regions of rss_mismatch_cases, and under `R_finite` alone with and without a slot prior: the `R_mismatch` trace and the `diagnosis` and `cs_sensitivity` tables of the track |
| `mismatch2-track-options` | 21 | 1 | 7132 | 33 MB | 16 | `track_fit` under `R_mismatch` with the control, `L`, `max_iter`, an estimated residual variance, a slot prior, a grid and a null weight |
| `mismatch2-nig` | 29 | 1 | 4173 | 21 MB | 22 | the NIG method under `R_finite` and under each `R_mismatch` mode, with one effect and with several, `alpha0` and `beta0`, a slot prior, `track_fit`, `refine`, `L_greedy` and `model_init` |
| `mismatch2-refine` | 33 | 1 | 3743 | 20 MB | 82 | `refine` under `R_finite` and `R_mismatch`, `R_finite = FALSE` included: decoy designs where a candidate is accepted, a slot prior, a grid, a null weight, `track_fit` and `model_init` |
| `mismatch2-warm` | 45 | 0 | 6697 | 36 MB | 12 | `L_greedy` and `model_init` under `R_finite` and `R_mismatch`, `R_finite = FALSE` included: starts from a fit with and without `R_finite_diagnostics`, from `susie_init_coef`, with more and with fewer effects, and with `track_fit` |
| `mrash-kernels` | 95 | 0 | 1971 | 16 MB | 26 | susieR's compiled `caisa_cpp` and `mr_ash_rss_cpp` on sizes either side of 4, 32 and 320 elements in `n`, `p` and the mixture components, both `sigma2` updates, fixed and given orders, starting values, correlated and null designs, and `random_order` from 1 to 1,000,000 variables in a fresh R process, before and after other draws |
| `mrash` | 110 | 12 | 1583 | 52 MB | 23 | `mr.ash` with and without an intercept and standardizing, both `sigma2` updates, the `sa2`, `pi`, `beta.init`, `sigma2`, `max.iter`, `min.iter` and `tol` options, the three update orders, the warning on the largest variance, constant and duplicate columns, the stops susieR raises, and `coef`, `predict`, `get.full.posterior`, `univar.order`, `absolute.order` and `path.order` |
| `mrash-rss` | 36 | 2 | 715 | 11 MB | 67 | `mr.ash.rss` from one to many variables: `var_y` given, missing and infinite, `z` with and without `shat`, starting values, standardizing, the fixed and estimated weights and residual variance, the ELBO on and off, 320 components without it, `n` and `max_iter` as doubles, and cpp11's stop on a fractional `n` or `max_iter` |
| `svd` | 44 | 4 | 219 | 57 MB | 7 | R's `svd(x, nu, nv)`: the standardized factor matrices `susie_rss_lambda` decomposes, from N3finemapping and the sketch panel, random shapes over every branch of `dgesdd` up to 1001 by 500, zero, identity, rank-deficient, ill-conditioned and clustered matrices, inputs scaled by 1e-300 to 1e200, factors dropped and truncated by `nu` and `nv`, and R's errors, `dgesdd`'s error code 1 on the gate's failing matrix included |
| `lambda-x` | 71 | 16 | 1627 | 15 MB | 15 | `susie_rss_lambda()` with a factor matrix `X`: its options on a low-rank simulated panel, where `lambda = "estimate"` is positive, and on a full-rank one, the sketch panel of rss_mismatch_cases and N3finemapping, a constant column, warm starts from `model_init`, panels of one and two rows, `maf` filters that keep two variables or none, traced and tracked fits, and the errors of the `X` route, lists of panels, a data frame and a missing `z` among them |
| `outcome` | 76 | 25 | 6502 | 31 MB | 16 | `susie_post_outcome_configuration()` with `method = "susiex"` on fitted objects: two, three, five and eight traits, `by = "fit"` and `"outcome"`, partial matching of `by` and `method`, list names and `outcome_names`, `prob_thresh` from 0 to 1, named, partly overlapping, disjoint and unnamed variants of different counts, fits from `susie_ss`, `susie_rss`, `susie_rss_lambda` and `susie_auto` and with the NIG method, a grid, both slot priors and a null weight, traits without credible sets, a single fit, fits made inside the call (`outcome_case`), and every stop susieR raises itself |
| `outcome-coloc` | 55 | 12 | 3785 | 28 MB | 14 | the same with `method = "coloc_pairwise"`: `p1`, `p2` and `p12`, two to 22 traits, variants aligned by name and reordered, a shared effect strong enough that the H3 term is the log of 0, N3finemapping, an empty table, fits made inside the call, and the stops on unnamed variant sets of different lengths and on no overlapping variant |
| `outcome-summary` | 37 | 8 | 2485 | 13 MB | 8 | `summary()` of either analysis and the lines its `print()` writes (`outcome_summary_case`): `signal_only`, `prob_thresh`, `ambiguous_lower`, colour on, off and `"auto"`, trait names that take a reserved column, hidden tuples and pairs, a summary with nothing to show, and the summary's stops |
| `chol-pivot` | 28 | 2 | 190 | 20 MB | 3 | R's `chol(x, pivot = TRUE, tol)` through `dpstrf`: rank-deficient `X'X` with `n + 1 < p` on both sides of the block size of 64, the standardized `X'X` and a correlation window of N3finemapping, full-rank, zero, all-ones, tied and duplicated inputs, a negative, indefinite, NaN and infinite entry, an asymmetric input, `tol` of 0 and 1e-8, R's rank-deficiency warning, and its stops |
| `solve` | 22 | 7 | 83 | 1 MB | 1 | R's `solve(a, b, tol)` through `dgesv`, `dlange` and `dgecon`: 2 by 2 systems shaped like SuSiE-inf's moment update, orders 1 to 129, a matrix `b`, NaN and infinite values, `tol` of 0 and 0.5, and R's exact and computational singularity stops with the `%g` of the reciprocal condition number |
| `logsumexp` | 24 | 0 | 72 | 2 MB | 1 | `matrixStats::logSumExp(lx)`: lengths 0 and 1, NaN, NA and infinities in every position, ties of the maximum, values past `exp`'s range, and vectors of up to 100,000 values close to their maximum, where a `long double` accumulator would differ |
| `inf` | 45 | 3 | 3119 | 23 MB | 9 | `susie(X, y, unmappable_effects = "inf")` on N3finemapping, a simulated, a wide and a block-LD design: every prior method, the overrides of `intercept`, `standardize` and `estimate_residual_variance`, the residual variance bounds, `null_weight`, `prior_weights`, slot priors with and without a skip threshold, a grid with and without weights, `L_greedy`, `model_init` from an `inf` fit and from a plain one, `track_fit`, traced fits, the credible-set options, and the MLE, NIG and `refine` stops |
| `inf-ss` | 35 | 4 | 1790 | 17 MB | 8 | `susie_ss` and `susie_rss` with `unmappable_effects = "inf"`: the eigen branch and the pivoted Cholesky branch with R's warning, `X_colmeans`, `check_prior`, slot priors, a grid, `L_greedy`, `model_init`, `track_fit`, `bhat` and `shat` with `var_y`, the two fits susieR returns after the moment update leaves `sigma2 = 0` (it was the last update, or the prior variance is fixed), the stop of `solve` on a zero `XtX`, and the MLE and `refine` stops |
| `inf-getters` | 13 | 0 | 100 | 7 MB | 5 | `coef`, `predict` with and without `newx`, `susie_get_pip`, the posterior mean and sd and `susie_get_cs` on SuSiE-inf fits, whose total effect adds `theta` |
| `inf-mismatch` | 21 | 1 | 2554 | 12 MB | 3 | `susie_rss` with `unmappable_effects = "inf"` and `R_finite` or `R_mismatch`: the finite-reference inflation in the SuSiE-inf regression, every `R_mismatch` mode with and without `R_finite`, the one-effect start, `track_fit` with the `R_mismatch` trace, slot priors, a grid, EM, `L_greedy`, `model_init` and the `refine` stop |
| `inf-gaps` | 2 | 0 | 52 | 0.3 MB | 0 | `susie_trendfilter` with `unmappable_effects = "inf"` at orders 0 and 1: susieR's fits, which decompose the all-zero placeholder of the trend-filtering `X`. The port refuses them; no lane compares them, and the Rust test `inf_gaps_are_refused_where_susier_returns_an_inconsistent_fit` checks the refusal |
| `sparse-kernels` | 114 | 0 | 1950 | 25 MB | 10 | the products and column statistics of a sparse `X` in Matrix 1.7-4, `X %*% b`, `crossprod(X, y)`, `M %*% t(X)`, `colSums`, `colMeans` and susieR's one-pass sd, with and without the centring and scaling `compute_colstats` derives: one to 1000 rows, 50% to 99.9% zeros, genotype, wide, tiny, signed-zero and cancelling values, all-zero, empty and constant columns, and the `dgRMatrix` and `lgCMatrix` classes |
| `sparse` | 41 | 4 | 1285 | 7 MB | 11 | `susie` on a `dgCMatrix`: `L`, `standardize` and `intercept`, the optim, EM and simple prior methods, fixed prior and residual variances, prior and null weights, names, coverage and purity options, `na.rm`, the stops on an NA in `y` and in `X`, the stops susieR raises before the port's refusals, z scores, the skipped CS extension, `max_iter`, `tol`, PIP convergence and traces, a `dgRMatrix`, an `lgCMatrix`, stored zeros, an empty column, a constant column of small sd, and the `sparse_susie_eval.Rmd` vignette |
| `sparse-options` | 23 | 0 | 726 | 3.7 MB | 5 | the NIG method with and without `alpha0` and `beta0`, the MLE method, `check_null_threshold`, `prior_tol`, the residual variance bounds, `refine`, `L_greedy` with `greedy_lbf_cutoff`, `model_init` from a fit and from `susie_init_coef`, `s_init` from a fit, `track_fit`, a grid, both slot priors and `susie_auto` on a sparse `X` |
| `sparse-gaps` | 7 | 5 | 92 | 0.4 MB | 1 | what the port refuses on a sparse `X`, as susieR does it: a constant column whose one-pass sd is NaN, on which `susie` stops by accident with the defaults, without scaling and with NIG, and returns a NaN objective with a fixed residual variance; the `dgTMatrix` form and one row, where it stops by accident; and `unmappable_effects = "inf"`, which it fits through a dense copy. No lane compares them; the Rust test `sparse_gaps_are_refused` checks each refusal |
| `potrf` | 46 | 10 | 176 | 9 MB | 3 | R's `chol(x)` through `dpotrf`, `chol2inv(x)` through `dpotri` and `backsolve(r, x, upper.tri, transpose)` through `dtrsm`: orders on both sides of the block boundaries 64, 128 and 192, correlation matrices, the ridged `S_r` of `safe_pd_decomp`, a filled lower triangle, upper and lower, transposed and not, vectors and matrices of right-hand sides, failing minors inside later blocks, a NaN pivot, rank-deficient and asymmetric inputs, and R's stops |
| `cov2cor` | 25 | 1 | 74 | 1.7 MB | 1 | `stats::cov2cor(V)` and susieR's `safe_cov2cor(V)`: covariances of orders 5 and 129, standardized panels shorter and taller than wide, a constant column, zero, negative, NaN, NA and infinite variances with R's warnings, order 1, an asymmetric input, and the stop on a matrix that is not square |
| `panels` | 20 | 0 | 8650 | 38 MB | 14 | `susie_rss()` with a list of `R` panels: the rss_mismatch vignette's `multi_panel` case, two and three panels with interior weights and with a weight of 0, the prior and residual variance options, the convergence options, variable names, a small `n_purity`, and traced fits |
| `panels-options` | 29 | 0 | 2453 | 13 MB | 18 | `susie_rss()` with a list of `R` panels and `refine`, `L_greedy`, `model_init`, `s_init`, slot priors, a grid with and without weights, `null_weight`, `prior_weights`, `z_method`, a `maf` filter, the credible-set options, `standardize`, a missing and an infinite z, panels that are not positive semidefinite or not symmetric, `track_fit`, `alpha0` and `beta0`, `tol`, `prior_tol`, `scaled_prior_variance`, the residual variance bounds, `check_prior` and `greedy_lbf_cutoff` |
| `panels-x` | 17 | 0 | 3359 | 17 MB | 34 | `susie_rss()` with a list of factor matrices `X`: panels with more rows in all than variables and with fewer, where the weights are found in the joint reduced basis, two and three panels, the potrf gate's panels, a constant column, centered panels, and the options that change the fit |
| `panels-mismatch` | 24 | 1 | 6611 | 31 MB | 19 | `susie_rss()` with a list of panels and `R_finite` or `R_mismatch`: one reference size and one per panel, every `R_mismatch` mode, the MAP estimator, an estimated residual variance, a slot prior, `track_fit`, traced fits, three panels, the vignette's panels, factor matrices with `R_finite = TRUE` above and below the joint rank, single-panel fits that all stop on the `eb_mix` gate, as the final fit then does, and the names of the first named `R` panel and of `X` panels |
| `panels-one` | 30 | 0 | 3083 | 16 MB | 22 | `susie_rss()` with a list of one panel, which returns the joint fit itself: `R`, a tall `X` and a short `X`, with `R_finite`, `eb` and `eb_mix`, a slot prior, `null_weight`, an estimated residual variance, `track_fit`, `refine`, a traced fit, `R_finite` with a slot prior, a named `X` panel, and a single-panel fit that stops while the joint fit goes on |
| `panels-stage1` | 11 | 0 | 9013 | 38 MB | 11 | the joint fit of a list of panels that `susie_rss()` reads `omega_weights` from and discards (`panel_stage1_case`): `R` and `X` lists, two and three panels, the reduced evaluator, `R_finite` and `R_mismatch`, and traced fits. Python has no entry point for it |
| `panels-errors` | 19 | 19 | 102 | 2.1 MB | 6 | the stops susieR raises on a list of panels: `bhat` and `shat`, `var_y`, a missing or invalid `n`, panels of the wrong shape, `z` of the wrong length, both `R` and `X`, `R_finite = TRUE` with `R` panels and `R_finite` of the wrong length or sign, NIG without `n`, a missing value in a panel, an empty list with `L` given, a `maf` of the wrong length, and the stops that come before what susieR fails on by accident |
| `panels-gaps` | 13 | 10 | 428 | 2.6 MB | 9 | what the port refuses on a list of panels, with what susieR does: NIG, `unmappable_effects = "inf"`, `"ash"` with factor matrices, factor matrices below the joint rank with a `maf` filter, a null weight or a missing z, an empty list without `L`, `init_only`, a list of one short `X` panel with `R_mismatch` and a `maf` filter or a null weight, and a list of one panel with `verbose = TRUE`. No lane compares them; the Rust test `panel_gaps_are_refused_with_their_cause` checks each refusal. `ash-r`, `"ash"` with `R` panels, which susieR fits, was recorded before the port had SuSiE-ash; the Rust test `panels_with_ash_match_the_fixture` compares it |
| `ash` | 40 | 3 | 1695 | 19 MB | 15 | `susie(X, y, unmappable_effects = "ash")` on simulated, block-LD with a polygenic background, wide, N3finemapping and `unmappable_data` designs: the prior methods, a fixed prior and residual variance, the residual variance bounds, both slot priors and a skip threshold, a grid with and without weights, prior weights, `L_greedy`, `model_init` from an ash fit and a plain one, `track_fit`, traced fits, one iteration, a fit that converges at its first iteration, the overrides of `intercept`, `standardize` and `convergence_method`, the MLE method, one variable, names, the credible-set options, `susie_auto`, and the NIG, EM and `refine` stops |
| `ash-archived` | 22 | 3 | 829 | 11 MB | 8 | the same with `unmappable_effects = "ash_filter_archived"`, susieR's archived masking, which takes no default slot prior |
| `ash-ss` | 34 | 2 | 1465 | 16 MB | 17 | `susie_ss` and `susie_rss` with either ash value: the `mr.ash.rss` fits of the summary statistics, the NIG and EM methods susieR fits there, the MLE method, a fixed residual variance, a slot prior, a grid, `L_greedy`, `model_init`, `track_fit`, traced fits, `standardize`, `check_prior`, `X_colmeans` and `y_mean`, one variable, `bhat` and `shat` with `var_y`, a factor `X` of more rows than columns, and the stops on `refine` and on a fractional `n`, which cpp11 raises in `mr.ash.rss` |
| `ash-mismatch` | 13 | 0 | 1150 | 5.5 MB | 6 | `susie_rss` with SuSiE-ash and `R_finite` or `R_mismatch`: the finite-reference inflation with `theta` in the residual and the variance scale, every `R_mismatch` mode, both together, `track_fit`, a traced fit, a slot prior and the archived masking |
| `ash-getters` | 10 | 0 | 64 | 1.4 MB | 5 | `coef`, `predict` with and without `newx`, `susie_get_pip` with and without `prune_by_cs`, the posterior mean and sd and `susie_get_cs` on SuSiE-ash fits, whose total effect adds `theta` |
| `ash-panels` | 11 | 0 | 1266 | 5.8 MB | 17 | `susie_rss` with a list of `R` panels and either ash value: two and three panels and a list of one, the joint fit with and without an estimated residual variance, which alone refits `theta` inside it, one reference size per panel, `R_mismatch` and a slot prior |
| `ash-gaps` | 8 | 5 | 119 | 1.1 MB | 9 | what the port refuses with SuSiE-ash, as susieR does it: `null_weight` and a constant column, on which `susie` stops by accident and `susie_ss` and `susie_rss` return a fit of NaN, a sparse `X`, trend filtering and a low-rank `X`, where it stops by accident, and `susie_rss` without `n`, whose fit is NaN. No lane compares them; the Rust test `ash_gaps_are_refused` checks each refusal |

A kernel grid stops short of the arguments where R warns, because the port's kernels return
R's values and raise no warning: `gamma()` and `beta()` below 2.2e-308, where the result
overflows, and `digamma()` below 1e-304. `lgamma()` and `lbeta()` go down to 5e-324 and 1e-310.

A case that draws random numbers records the generator's state after the call, as `seed_after`,
which is `.Random.seed` without its kind code. The oracle's `rnorm_draws()`, `rbinom_draws()` and
`rmultinom_draws()` wrap R's functions to return it beside the value, so a port that returns
the same values from a different number of draws fails.

A `getters2` case never takes a fitted object as an input. The oracle's `posterior_samples_case()`,
`cs_attainable_case()`, `cs_correlation_case()` and `get_cs_case()` fit first, by `susie()`,
`susie_ss()` or `susie_rss()` as the arguments name, and then call the getter, all after one
`set.seed()`. The port does the same, so a case also pins what the fit leaves on the stream.

The `nig` slice has no case with `null_weight` or `susie_trendfilter`. susieR stops on both with
"missing value where TRUE/FALSE needed", which is an accident of an NA and not a check, and the
port refuses them (`crates/susie-core/tests/data_refusals.rs`). The NIG method under `R_finite`
and `R_mismatch` is in `mismatch2-nig`.

The `mixture` slice has no case with a grid and `null_weight`, a constant column,
`susie_trendfilter` at order 0, an infinite grid point or the NIG method. Under a grid susieR does
not zero the statistics of a variable without variance, and it stops with "missing value where
TRUE/FALSE needed", which is an accident of an NA and not a check. With the NIG method it runs a
Gaussian regression under the NIG objective. The port refuses all of them
(`mixture_refuses_what_susier_fails_on` in `crates/susie-core/tests/m3/kernels_and_priors.rs`,
and for `susie_trendfilter` the table of refusals in `python/tests/test_layouts_and_messages.py`). With one iteration and a
fixed residual variance susieR reaches no test of the missing value and returns a fit that holds
NaN, which the port refuses too. The six
`zscore-matrix-y-*` cases are not about the mixture prior. They pin that `fit$z` is a p by 1
matrix when `y` is a one-column matrix.

The slot cases are two slices because one file of the repository may not pass 1024 KB, and a
slice's lock has one line per file. For the same reason only the shorter fits record a trace.
Neither slice has a case whose prior starts from a negative weight or a missing one, has
a missing skip multiplier, or has an infinite `a_beta`, `b_beta` or `nu`. susieR checks none of
them. It stops with "missing value where TRUE/FALSE needed", which is an accident of an NA and not
a check, or returns the negative weight or an objective of NaN, and the port refuses them
(`slot_refuses_what_susier_fails_on` in `crates/susie-core/tests/m3.rs`).
`oracle/probes/slot-refusals.R` runs the infinite and the negative ones on the oracle, and the
`c_hat_init` and skip multipliers that are strings, `NULL` or vectors. A weight
above 1 is in the slice, because the first iteration replaces it. An infinite `C` is in the
slice, because susieR stops on it with its own message about an infinite ELBO. With `b_beta`
below 1 and a positive skip multiplier the skip threshold is the log of a negative number once
every slot is active. One iteration returns a fit with R's warning, which
`sim-bb-skip-nan-threshold-max-iter-1` locks, and a second stops on the NA, which the port
refuses. The slice also has no constructor call with an argument of the wrong type or length,
which a Rust caller cannot write, and Python's tests cover those stops. The oracle's
`coef_case()`, `predict_case()`, `posterior_mean_case()`, `posterior_sd_case()` and `pip_case()`
fit first and then call the getter, as the `getters2` helpers do.

The `mismatch2` cases are seven slices by call family, for the same limit, and the fits that run
to `max_iter` are cut to six to twelve iterations where a trace or a track records every one of
them. Three of those fits are in the slices a second time at full length, without the trace. A row
of the `R_mismatch` trace is 20 files, and a tracked fit holds its trace twice, so 50 sweeps are
2,000 files. No slice has the NIG method with `null_weight` or with a grid under `R_finite` or
`R_mismatch`, which the port refuses as it does without them, or a `mixture_reference_p` that is
a string or a vector, which a typed control cannot hold. `oracle/probes/rss-refusals.R` runs
those on the oracle. A cycle case is one whose fit matches the oracle only when the sweep after
an averaged alpha, and the variance update before it, read the averaged alpha. With the sweep reading the alpha from before the average, 10 cases of `mismatch2` and
`mismatch2-cycle` and one of `mismatch2-warm` fail, and with only the variance update reading
it, 8 cycle cases fail. The `lambda-negative-diag-*` cases pin that
`susie_rss_lambda` warns "NaNs produced" once for the whole of `R`, before any credible set, and
then stops on a purity of NaN when a set reaches the variable.

`mrash-kernels` is the Armadillo kernel gate ([`armadillo-gate.md`](gates/armadillo-gate.md)). It
calls susieR's compiled `caisa_cpp` and `mr_ash_rss_cpp` directly, on sizes either side of each
size at which Armadillo changes method, and `random_order` in a fresh R process. The cases pass
`mr_ash_rss_cpp` a copy of `w0`, because the compiled code writes the fitted weights into it, and
the recorded input would otherwise be the output. The `mrash` and `mrash-rss` slices have no case
that susieR fails on by accident or that returns a fit of NaN: an update order with a column `X`
lacks or a string other than `"random"`, `max_iter` below 1, `pi`, `R`, `w0` or `mu1_init` of
the wrong length, missing values, a constant `y`, and a path that no variable enters. The port
refuses each (`mrash_refuses_what_susier_fails_on` in `crates/susie-core/tests/m3.rs`), and
`oracle/probes/mrash-refusals.R` runs them on the oracle, with a standardized column without
variance and a fit that holds NaN, and shows in a fresh R process where Armadillo's stream
stands after each kind of refused random fit. With 320 or more mixture components
the ELBO of `mr_ash_rss_cpp` depends on the OpenMP thread count, so those cases leave it out.
The oracle's `mr_ash_coef_case()`, `mr_ash_predict_case()` and `mr_ash_full_posterior_case()`
fit first and then call the getter.

The ash slices run most of their cases on the block-LD design with a polygenic background added
by a `setup` line, so that `theta` is far from 0 and the masking acts. Three option cases equal the
default call on purpose: `ash/opt-elbo`, because SuSiE-ash forces PIP convergence with the hint
the default call raises too; `ash/opt-mle` and `ash-ss/ss-mle`, because the ash update replaces
the residual-variance method; and `ash-ss/ss-check-prior`, whose check passes. The fits draw
nothing from Armadillo's generator, because `mr.ash` runs with its sequential update order, and
`oracle/probes/ash-threads.R` shows them independent of the OpenMP thread count.
`oracle/probes/ash-combinations.R` runs every combination on the oracle, the refused ones among
them.

Most `outcome` cases pass fitted objects that their `setup` lines make, so a stop that only a
doctored object reaches, such as a NULL `lbf_variable`, can be locked. The oracle's
`outcome_case()` ([`oracle/R/outcome.R`](../oracle/R/outcome.R)) fits each trait first, from
its own argument list, and `outcome_summary_case()` returns the summary with the lines
`print()` writes, which `golden_capture()` does not record because `print()` writes with
`cat()`. Two inputs susieR fails on by accident have no case: two traits of one name, where
`data.frame()` stops on repeated row names, and a coloc pair whose H3 term is the log of a
negative number. The port refuses both (`outcome_refuses_repeated_trait_names` and
`outcome_logdiff_refuses_a_negative_difference` in
`crates/susie-core/src/post/outcome/tests.rs`). So does an `alpha` whose column names
differ from those of `lbf_variable`, which only an R object can carry and the Rust unit
test `outcome_stops_on_column_names_that_differ` covers.

## Datasets

Each case names a dataset builder from [`oracle/R/cases.R`](../oracle/R/cases.R).

| Builder | Source | Bindings |
|---|---|---|
| `N2finemapping`, `N3finemapping` | shipped data, `y_col` picks the column of `Y` | `X`, `y`, `true_coef` |
| `data_small` | shipped data; `cols` keeps the first columns of its 7430 | `X`, `y` (a 47 by 1 matrix, as shipped) |
| `FinemappingConvergence` | shipped data | `XtX`, `Xty`, `yty`, `n`, `z`, `true_coef` |
| `FinemappingConvergence1k` | `inst/datafiles/` in the susieR checkout | as above |
| `SummaryConsistency` | shipped data | `z`, `R` (the shipped `ldref`) |
| `SummaryConsistency1k` | `inst/datafiles/` in the susieR checkout | as above |
| `simulate_regression` | `tests/testthat/helper_testthat.R` in the susieR checkout, after `set.seed(sim_seed)` | `X`, `y`, `beta` |
| `sim_ld` | `set.seed(sim_seed)`, then a design with `ld` = `indep`, `ar1` or `block` | `X`, `y`, `beta` |
| `sim_decoy` | `set.seed(sim_seed)`, then two causal blocks and a decoy block correlated with both, each of 12 near-duplicate columns, and 40 noise columns | `X`, `y` |
| `changepoint` | `set.seed(sim_seed)`, then the piecewise-constant mean of `susie_trendfilter()`'s example plus noise, 80 points per `n_rep` | `y`, `mu` |
| `rss_mismatch` | shipped data `rss_mismatch_cases`; `case` picks one of its regions | that region's own fields: `z`, `R` or `X`, `n`, and by region `z_clean`, `flip_id`, `causal`, `z_insample` and `R_insample` |
| `sim_traits` | `set.seed(sim_seed)`, then a design as `sim_ld` draws it and one trait per element of `causal`, its causal columns times `effect` plus noise; `names` names the columns `rs1`, `rs2`, ... ([`oracle/R/outcome.R`](../oracle/R/outcome.R)) | `X`, `Y` |
| `N3traits` | shipped data N3finemapping, both traits | `X`, `Y` |
| `unmappable_data` | shipped data; `cols` keeps the first columns of its 5000, without the scaling attributes the shipped `X` carries | `X`, `y` |
| `none` | nothing; the case's `setup` lines build the data | |

The installed package excludes `inst/datafiles/` and `tests/`, so the builders read them from
`/opt/susieR-src`, the source tree the image installs susieR from.

Any dataset with `X` and `y` also gains these bindings on first use, unless the builder set them:
`n = nrow(X)`; `bhat`, `shat` and `z = bhat / shat` from `univariate_regression(X, drop(y))`;
`R = cor(X)`; `var_y = var(drop(y))`; and `XtX`, `Xty`, `yty`, `X_colmeans` and `y_mean` from
`compute_suff_stat(X, drop(y))`. `drop()` changes only `data_small`, whose matrix `y`
`compute_suff_stat` rejects (the `univariate/small-suff-stat` case records that error).

## Case files

A slice is a directory under `oracle/cases/`, holding one or more JSON files.

```json
{
  "slice": "ind-priors",
  "description": "every prior-variance method on simulate_regression seeds 1 to 20",
  "cases": [
    {"id": "sim01-em", "dataset": {"name": "simulate_regression", "sim_seed": 1}, "fn": "susie", "args": {"X": "X", "y": "y", "estimate_prior_method": "\"EM\""}, "seed": 1}
  ]
}
```

| Key | Meaning |
|---|---|
| `id` | the case directory name, unique in the slice |
| `dataset` | the builder name and its parameters |
| `setup` | optional R lines run before the call, such as `fit <- susie(X, y)` or `z[5] <- NA` |
| `fn` | the function, as R source (`susie`, `susieR:::sufficient_stats_constructor`) |
| `args` | argument names and R source for their values, in call order |
| `seed` | passed to `set.seed()` before `setup` and again immediately before the call |
| `trace` | optional; `true` records a trace entry after every `single_effect_update()` |
| `expect` | optional; `value` (the default), `error` or `any` |
| `error` | required with `expect` of `error`; a substring the error message must contain |

The generator builds the call text from `fn` and `args`, for example
`susie(X = X, y = y, estimate_prior_method = "EM")`, and records it as the case's `call`. The
golden `inputs` node holds every argument's evaluated value under its argument name. Arguments the
call omits take susieR's defaults, so the Rust side must apply the same defaults.

`setup` lines run in a frame of their own, so a case that edits `z` or `R` never changes another
case on the same dataset.

To add a case, append an object to a slice's JSON file and run that slice twice. Then regenerate
`m1 m2a m2b m3` and commit the new `out/corpus.lock` and `out/corpus-lock/` as `oracle/corpus.lock` and
`oracle/corpus-lock/`.

To add a slice, add its case files: a directory `oracle/cases/<slice>/` for `m1`, or
`oracle/cases/<group>/<slice>.json` for `m2a`, `m2b` or `m3`. Then regenerate the locks as above,
add a row for the slice, with its case count, to its group's table under [Slices](#slices), and
commit its fixtures under `tests/fixtures/<group>/<slice>/` where a fixture test reads every slice
of its group: the Rust tests for `m2a` and `m3`, and
`python/tests/test_rss_diagnostics_and_mismatch.py` for `m2b`. No list of slices needs an edit.
[`oracle/gen_corpus.R`](../oracle/gen_corpus.R) reads the case layout through
[`oracle/R/slices.R`](../oracle/R/slices.R). [`oracle/corpus-lanes.txt`](../oracle/corpus-lanes.txt) says, by glob
pattern, which checks compare each slice, and the corpus tests (through
[`corpus_slices.rs`](../crates/test-harness/src/corpus_slices.rs)) and the lane scripts (through
[`oracle/lib/slices.sh`](../oracle/lib/slices.sh)) read both.
`cargo test -p susie-test-harness --test corpus_slices` fails, naming the slice, until the layout,
the lock, the lane lines and the tables agree, and while no lane line takes the slice.

A new `m3` slice joins the `m3` lane, the Python `regress` and `control-m3` steps, and the
`oracle/python/lanes.sh` feature step whose patterns match it. A slice named `<name>-gaps` holds
only refusals and must be in `m3`. The corpus lanes leave it out, and
`every_gaps_case_is_refused_or_matches_the_fixture` in `crates/susie-core/tests/m3.rs` requires a
fixture for each of its cases, each refused by the port or equal to its fixture. A slice whose
outputs `oracle/m2b/control.py` cannot flip fails `control-m3` until it joins that step's
exclusions.

### Errors

A case with `expect` of `error` or `any` records an R error as its output instead of stopping the
generator. The output is a list node with one item, `message`, holding `conditionMessage(e)`, and
a `class` attribute holding the condition's class, such as
`["simpleError", "error", "condition"]`. A fit never has class `error`. The case's `messages` still
list every message and warning raised before the error. This keeps error cases inside format
version 1, whose readers accept only `message` and `warning` entries in `messages`.

`expect` guards the corpus: when a case marked `value` raises an error, a case marked `error`
returns a value, or its error message lacks the case's `error` text, generation stops and names
the slice and case. The fuzz generator uses `any`.

## Determinism

Each case sets its own seeds and runs in its own frame, so a slice gives the same bytes whether it
is generated alone or inside `m1`. Armadillo's random generator is the exception: `set.seed`
does not reach it, and it runs on through the R process. So the cases that draw from it,
`random_order` and `mr.ash` with `update.order = "random"`, each run in a fresh R process
(`in_fresh_r()` in [`oracle/R/mrash.R`](../oracle/R/mrash.R)). A case that needs the stream
moved on names the earlier `random_order` calls, and the fresh process makes them first. Slices
generated one per container matched the lock of a full run. On 2026-11-16, under Rosetta, a full `m1` generation produced `oracle/corpus.lock` and `oracle/corpus-lock/`, and
`tools/reproduce.sh` run from a fresh clone of the branch generated the corpus again and matched
all 14,129 hashes. An earlier 347-case version of the corpus also hashed identically across two
full generations. These runs share one image build; a cold rebuild and a native x86_64 run have
not been checked.

Tracing does not change the fit. `ind-datasets/n3-y1` and `ind-trace/n3-y1` make the same call,
and every input and output leaf file is byte-identical between them, as it is for `n2-y1`.

## Fuzzing

```bash
oracle/run.sh oracle/fuzz/gen_fuzz.R 20261116 100
```

[`oracle/fuzz/gen_fuzz.R`](../oracle/fuzz/gen_fuzz.R) draws `count` random but valid problems
from `seed` and writes each as a golden case under `out/fuzz/seed-<seed>/`. Problems include
`susie`, `susie_ss`, `susie_ser`, `susie_rss` (with or
without `n`, `refine`, `L_greedy`, `NIG`, `prior_variance_grid`, `slot_prior_*`,
`unmappable_effects = "inf"|"ash"|"ash_filter_archived"`, `R_finite`/`R_mismatch`, and multi-panel
`R`/`X`), `susie_rss_lambda` (with `R` or `X`), `susie_auto`, `susie_trendfilter`,
`estimate_s_rss`, `kriging_conditional_dist`, sparse `X` (`dgCMatrix`, `dgRMatrix`, `lgCMatrix`),
`mr.ash` / `mr.ash.rss`, and `susie_post_outcome_configuration` (`susiex` and `coloc_pairwise`).
On macOS arm64 (`Darwin`), `gen_fuzz.R` skips the Armadillo-dependent `ash` and `mr.ash` draws that `pysusie`
intentionally refuses there, while keeping Linux x86_64 `(seed, i)` streams unchanged. Errors are
recorded as outputs.

Case `i` depends only on `seed` and `i`, so the first cases of a long run equal a short run with
the same seed. The run also writes `cases.json` in the case-file format above, so a failing case
can be promoted into a corpus slice by copying its object, and `out/fuzz/seed-<seed>.lock` with
the hash of every file. A promoted case regenerates the same bytes through `gen_corpus.R`.

[`.github/workflows/oracle-fuzz.yml`](../.github/workflows/oracle-fuzz.yml) runs nightly on a
native x86_64 runner. It builds the image, checks `oracle.lock`, generates 100 cases from the UTC
date twice, fails if the two locks differ, and uploads the cases as an artifact. It then builds
the wheel in the test container and runs the `fuzz` step of
[`oracle/python/lanes.sh`](../oracle/python/lanes.sh), which diffs every case through
`python -m susie_parity` and uploads `fuzz.json`. The step fails on any case that does not
match bit for bit, on a refusal, on any `not_exposed` case, and on a seed in which no case was
compared.

The same diff runs outside CI. On x86_64 Linux:

```bash
oracle/run.sh oracle/fuzz/gen_fuzz.R 20261116 100
SUSIE_STREAM_CORPUS=0 oracle/kernels/test-linux.sh --version
oracle/python/lanes.sh out/fuzz out/fuzz-report build corpus fuzz
```

On macOS arm64, against the macOS oracle, with the wheel from `oracle/macos/wheel.sh`:

```bash
SUSIE_ORACLE_OUT=/tmp/fuzz oracle/macos/run.sh oracle/fuzz/gen_fuzz.R 20261116 100
oracle/macos/wheel.sh /tmp/fuzz-dist /tmp/fuzz-venv --parity
PYTHONPATH="$PWD/tools/parity_py" /tmp/fuzz-venv/bin/python -m susie_parity \
  --corpus /tmp/fuzz/fuzz/seed-20261116
```
