# Python API guide

## Fitting a model

`pysusie` exposes `susie`, `susie_ss`, `susie_rss` and `susie_ser` with susieR's argument names,
`univariate_regression`, `calc_z`, `compute_marginal_bhat_shat` and `compute_suff_stat` for
marginal regressions and sufficient statistics, and `fit_loci` to fit independent loci
concurrently under one thread budget. Fits run on x86_64 Linux
and macOS arm64, the oracles' platforms; other platforms raise `NotImplementedError`. On macOS
arm64 `mr_ash`, `mr_ash_rss` and `unmappable_effects = "ash"` or `"ash_filter_archived"` raise it
too: the macOS oracle's susieR is compiled locally, and its Armadillo code gives other bits with
another compiler.

`None` is R's `NULL` wherever susieR's default is `NULL`. Where susieR tells an argument left out
apart from one given as `NULL`, as `predict` does for `newx` and `susie_rss_lambda` for `lambda`,
`None` means left out, so `predict(fit, newx=None)` returns `fit.fitted` where susieR's
`predict(fit, newx = NULL)` stops. The port departs from susieR here on purpose, because Python
has no `missing()` and code that passes `newx=None` through should keep working.

```python
import numpy as np
import pysusie

R = np.load("ld.npy", mmap_mode="r")  # read in place, never copied
fit = pysusie.susie_rss(z, R, n=574, L=10)
fit.pip                               # posterior inclusion probabilities
fit.sets.cs                           # credible sets, indices from 0

ser = pysusie.susie_ser(z=z, n=574)  # single-effect regression without an LD matrix
ss = pysusie.compute_suff_stat(X, y) # sufficient statistics for susie_ss()
uni = pysusie.univariate_regression(X, y)
```

## Checking variant order

Fits and getters read matrices in place and let other Python threads run meanwhile. Do not
change an array while another thread runs a call that reads it.

`susie_rss` and `susie_rss_lambda` pair summary statistics and reference variants by position.
If the orders differ, a high inclusion probability can end up on the wrong variant. Pass
`check_variant_order=True` to check the names before fitting. Use the labels from each input
independently. Assigning the same labels to both inputs would hide a difference in order.

```python
z = pysusie.Named([0.2, 6.1, 6.0], names=["rs1", "rs2", "rs3"])
ids = ["rs1", "rs2", "rs3"]
R = pysusie.Named(np.eye(3), rownames=ids, colnames=ids)
fit = pysusie.susie_rss(z, R, n=500, L=1, check_variant_order=True)
```

String labels from a pandas Series and DataFrame work too. The check requires a unique,
nonempty name for each `z` or `bhat` entry and matching column names on every `R` or `X` panel.
It also checks `R` row names when present and the names of per-variant `shat` values. If any
DataFrame row label on `R` is a string, all rows must have matching string labels. A numeric
index counts as unnamed. A shared scalar `shat` needs no name. A mismatch raises `ValueError`
with the first differing zero-based index. The check leaves all inputs in their original order.

## LD diagnostics and reference panels

`susie_rss_lambda` fits the LD-regularized likelihood, and `estimate_s_rss` and `kriging_rss` are
susieR's checks of z-scores against an LD matrix. All of them need the eigendecomposition of `R`,
which an `LD` object computes once and shares:

```python
ld = pysusie.LD(R)
s = pysusie.estimate_s_rss(z, ld, n=574)
flipped = pysusie.kriging_rss(z, ld, n=574, s=s, seed=1).outliers  # possible allele flips
fit = pysusie.susie_rss(z, ld, n=574, R_mismatch="eb")
```

`kriging_rss` draws random numbers as susieR does, so its `logLR` column changes between calls
unless you pass `seed`. `seed=1` stands for R's `set.seed(1)`.

The decomposition is LAPACK 3.12.0's `dsyevr`, compiled from the Fortran sources in
[crates/susie-lapack](../crates/susie-lapack) so that it matches R's `eigen()` bit for bit
([docs/gates/eigen-gate.md](gates/eigen-gate.md)). Building the wheel therefore
needs gfortran and a C compiler; installing a built wheel needs neither.

`susie_rss_lambda` also takes the reference panel itself, a B by p factor matrix `X`, in place of
`R`. As susieR does, it standardizes the columns of `X`, decomposes it with LAPACK's `dgesdd`, which
matches R's `svd()` bit for bit ([docs/gates/svd-gate.md](gates/svd-gate.md)), and
multiplies by `X` instead of forming `R`. A list of panels stops with susieR's message:

```python
fit = pysusie.susie_rss_lambda(z, X=X, n=574, lambda_="estimate")
```

`R_finite` and `R_mismatch` let `susie_rss` allow for a reference panel that is small or does not
match the summary statistics. They combine with the rest of what `susie_rss` takes: `refine`,
`L_greedy`, `model_init`, the NIG method, a slot prior, and `track_fit`, which then records how the
correction moved from sweep to sweep:

```python
fit = pysusie.susie_rss(z, ld, n=574, R_finite=500, R_mismatch="eb_mix", track_fit=True)
fit.trace["diagnosis"]["iteration"]   # lambda_bias, Q_art and the residual checks of each sweep
fit.trace["cs_sensitivity"]           # how far the correction moved each credible set
```

A fit started from another with `model_init` reports that fit's one-effect model and
`R_mismatch_init` as its own, as susieR does, because a fit that starts from another makes
neither. For the same reason a fit that refinement replaced has neither.

## Residual variance

`estimate_residual_method="NIG"` is susieR's correction for small samples: it integrates the
residual variance out under an inverse-gamma prior instead of plugging in an estimate. It works in
`susie`, `susie_ss` and `susie_rss`, and the fit reports each effect's residual variance as `rv`:

```python
fit = pysusie.susie(X, y, L=1, estimate_residual_method="NIG")
```

It follows susieR where susieR overrides what was asked: the residual variance is estimated, the
prior variance is updated by EM, `tol` defaults to 1e-6, and a fit with `L > 1` converges on the
PIPs. The gamma functions it needs are ports of R's own, so the fit matches R bit for bit.

## Prior variance grids

`prior_variance_grid` gives each effect a fixed mixture-of-normals prior in place of one
estimated prior variance. It works in `susie`, `susie_ss`, `susie_rss` and `susie_rss_lambda`, and
the fit reports the log Bayes factor of every variable at every grid point as `lbf_grid`:

```python
grid = np.var(y, ddof=1) * np.array([0.01, 0.05, 0.2])
fit = pysusie.susie(X, y, L=10, prior_variance_grid=grid, mixture_weights=[0.5, 0.3, 0.2])
fit.lbf_grid[0]                       # p by 3, for the first effect
```

The weights are uniform by default. As in susieR the grid turns the estimation of the prior
variance off, whatever else the call asks for, and `V` reports the weighted mean of the grid for
every effect it does not trim. Some combinations raise `NotImplementedError`. Under a grid susieR
fails by accident on a variable without variance, which `null_weight`, a constant column and
`susie_trendfilter` at order 0 each bring, and on an infinite grid point. With the NIG method it
returns a fit whose objective does not belong to its posterior.

## Slot priors

`slot_prior` puts a prior on how many of the `L` effects are active, so a fit with a generous `L`
does not have to use all of them. `slot_prior_betabinom` and `slot_prior_poisson` make the two
priors susieR has, and they work in `susie`, `susie_ss`, `susie_rss` and `susie_rss_lambda`:

```python
fit = pysusie.susie(X, y, L=10, slot_prior=pysusie.slot_prior_betabinom())
fit.slot_weights                      # each effect's probability of being active
fit.C_hat                             # their sum, the expected number of active effects
```

Each effect then counts with its slot weight in the fitted values, the PIPs and the intercept. As
in susieR the fit converges on the PIPs, and it logs a hint when the prior is left at its
defaults. The fit also reports the prior's `a_beta` and `b_beta`, or the `a_g` and `b_g` of the
Gamma posterior under `slot_prior_poisson`. A prior that starts from a negative weight, or
has a missing weight or skip multiplier, or an infinite `a_beta`, `b_beta` or `nu`, raises
`NotImplementedError`: susieR checks none of them and either fails by accident or returns a slot
weight below 0 or an objective of NaN. As in susieR, the constructors store `c_hat_init` and
`skip_threshold_multiplier` without checking them. A fit ignores a `c_hat_init` whose length is
not `L`, and refuses a string, a complex number or a list where susieR's fit fails on one.

## SuSiE-inf

`unmappable_effects="inf"` is SuSiE-inf: the sparse effects plus an infinitesimal effect on every
variable, `theta`, whose variance `tau2` the fit estimates with the residual variance by the
method of moments. It works in `susie`, `susie_ss` and `susie_rss`:

```python
fit = pysusie.susie(X, y, L=10, unmappable_effects="inf")
fit.tau2, fit.theta                   # the infinitesimal variance and effects
fit.omega_var, fit.XtOmegay           # susie only, as susieR leaves them
```

As in susieR the fit centers and scales `X` and estimates the residual variance whatever the call
says, with a hint, converges on the PIPs, and stops on `refine` and on the MLE and NIG methods.
`fitted` and the intercept include `theta`. It works with the prior methods, slot priors, a
grid, `L_greedy`, `model_init` and `track_fit`, bit for bit, through ports of R's pivoted
Cholesky and `solve` over the vendored LAPACK and of `matrixStats::logSumExp`
([`chol-solve-gate.md`](gates/chol-solve-gate.md)). Some calls raise
`NotImplementedError`. In `susie_rss` susieR fails by accident with a low-rank `X`, with one
variable, with the NIG method, and when its moment update leaves the residual variance at 0, which
`n + 1 < p` or a missing `n` brings; with NIG or one variable `susie_ss` fails too. With `R_finite` or
`R_mismatch` the finite-reference inflation enters the SuSiE-inf regression as it does in
susieR. `susie_trendfilter` with SuSiE-inf is refused: susieR decomposes the all-zero
placeholder of its trend-filtering `X`, not the basis the fit uses.

With `init_only=True`, the constructor decomposes `X` or `XtX` once, as susieR's does, and keeps
the decomposition with the prepared data. `ibss_initialize`, `get_objective` and `susie_workhorse`
read it from there. The prepared data and every model from `ibss_initialize` share it, so the
eigenvectors stay in memory until the last of them is gone. A rank-deficient `XtX` gives its
warning from the constructor call, and from no later phase. The refusals that come from the
decomposition, such as one variable, or a low-rank `X` in `susie_rss`, are raised there too.

## SuSiE-ash

`unmappable_effects="ash"` is SuSiE-ash: the sparse effects plus dense unmappable effects
`theta`, which `mr_ash` (on `susie`) or `mr_ash_rss` (on `susie_ss` and `susie_rss`) refits after
every sweep on the residual of the effects the fit trusts. Where an effect is still being resolved
`theta` is held at 0. A final pass after the loop fits `theta` on the residual of every sparse
effect:

```python
fit = pysusie.susie(X, y, L=10, unmappable_effects="ash")
fit.theta, fit.tau2                   # the unmappable effects and their variance
fit.ash_pi                            # the mixture weights of the last mr.ash fit
```

Without a `slot_prior` the fit takes `slot_prior_betabinom()`, with susieR's hint.
`"ash_filter_archived"` is susieR's archived masking, without that default. As in susieR the fit
centers and scales `X`, converges on the PIPs, refits `theta` even with a fixed residual variance,
and stops on `refine`; `susie` also stops on the NIG method and on `estimate_prior_method="EM"`,
which `susie_ss` and `susie_rss` fit. `fitted`, the intercept, `coef` and `predict` include
`theta`. It works with the prior methods, slot priors, a grid, `L_greedy`, `model_init`,
`track_fit`, `susie_auto`, `R_finite` and every `R_mismatch` mode, bit for bit. Some calls raise
`NotImplementedError`. susieR fails by accident in `susie` on a column without variance (a
constant column, or the null column of `null_weight`), on a sparse `X`, in `susie_trendfilter` and
on a low-rank `X` in `susie_rss`, and returns a fit of NaN in `susie_ss` and `susie_rss` on a
column without variance or with `n = 2`, which `susie_rss` without `n` uses.

With `init_only=True`, the constructor builds the correlation matrix of `X` or `XtX` and its LD
neighbourhoods once, as susieR's does, and keeps them with the prepared data; on `susie` it keeps
the standardized `X` too. `ibss_initialize`, `get_objective` and `susie_workhorse` read them from
there, and any warning or error from building them comes from the constructor call, as in
susieR: an infinite entry of `X` stops it with "missing value where TRUE/FALSE needed". susieR's
constructor accepts a column without variance, a low-rank `X` in `susie_rss` and `n = 2`, so their
`NotImplementedError` still comes from `ibss_initialize`, `get_objective` and `susie_workhorse`.
Before any update has fitted `theta`, `ibss_finalize` returns `tau2` 0, `theta` all zeros and
`ash_pi` None, as susieR's has no `ash_pi`.

## Sparse inputs

`susie` and `susie_auto` take a sparse `X` and fit it as susieR fits a `dgCMatrix`, without ever
making it dense, so memory grows with the non-zeros. SciPy's CSC and CSR matrices and arrays work,
or any object with `indptr`, `indices`, `data` and `shape`; SciPy is not a dependency and is never
imported. A CSC matrix of float64 values with int32 indices is read in place:

```python
import scipy.sparse
fit = pysusie.susie(scipy.sparse.csc_matrix(X), y, L=10)
```

The products and column sums are ports of the Matrix package's (CHOLMOD's `sdmult` and
`Csparse_colsum`), in their order of additions, so the fit matches susieR's on the same sparse
matrix bit for bit ([`sparse-gate.md`](gates/sparse-gate.md)). It need not match the
dense fit of the same matrix: susieR computes a sparse column's sd by a one-pass formula. A CSR
matrix is reordered into CSC and unsorted indices are sorted, on a copy that adds nothing.
Duplicated indices raise `ValueError`, as R's `dgCMatrix` cannot hold them, and the `bsr`, `dia`,
`dok` and `lil` formats raise `TypeError` with a pointer to `tocsc()`. Some calls raise
`NotImplementedError`. susieR fails by accident on the triplet (`coo`) form, on a sparse `X` of
one row, on a constant column whose one-pass variance rounds below zero (with a fixed residual
variance it returns a NaN objective instead), on a sparse `XtX` in `susie_ss`, a sparse `R` in
`susie_rss` and `susie_rss_lambda`, a sparse `X` in `mr_ash`, and `unmappable_effects="ash"` with a sparse `X`.
Three more are refused although susieR accepts them. `unmappable_effects="inf"` with a sparse
`X`, which susieR fits on a dense standardized copy. `susie_rss_lambda` with a sparse factor `X`,
not ported yet. And a sparse `X`
or `newx` in `susie_get_cs`, `get_cs_correlation` and `predict`, the getters that take one:
pass the matrix `.toarray()` for the dense route, which need not match susieR's sparse product
bit for bit. `susie_rss` with a sparse `X` stops with susieR's message. `compute_suff_stat` accepts
CSC and CSR inputs and computes the dense sufficient statistics without copying `X` to a dense
matrix. `univariate_regression`, `calc_z` and `compute_marginal_bhat_shat` require dense inputs.
The z-scores of `compute_univariate_zscore` are computed on a dense copy after susieR's hint, as
susieR computes them.

## Multiple reference panels

`susie_rss` also takes a list of reference panels, `R=[R1, R2]` or `X=[X1, X2]`, for summary
statistics whose samples no single panel matches. As in susieR it fits each panel alone, starts a
joint fit from the panel whose fit has the largest ELBO, and moves the weight of each panel's LD
once per iteration of that fit. The result is a fit on the reference those weights form, with
the weights as `omega_weights` and the fits to each panel alone as `single_panel_fits`:

```python
fit = pysusie.susie_rss(z, [R_afr, R_eur], n=800)
fit.omega_weights                     # the weight of each panel
fit.single_panel_fits[0].pip          # the fit to the first panel alone
```

A list of one panel returns the joint fit itself. `R_finite` takes one size for every panel or
one per panel, and `R_mismatch` and a list of `R` panels with `unmappable_effects="ash"` work as
in susieR. The fits match susieR bit for bit, through
LAPACK's blocked Cholesky above order 64 and ports of `cov2cor` and `safe_cov2cor`
([`potrf-gate.md`](gates/potrf-gate.md)). Some calls raise `NotImplementedError`: a
list with the NIG method or `unmappable_effects="inf"`, and a list of factor matrices with
`"ash"`, where susieR fails by accident; factor matrices with fewer rows in all than variables
together with `maf`, `null_weight` or a missing z-score, and one such panel with `R_mismatch` and
`maf` or `null_weight`, where susieR fails by accident; one panel with `verbose=True`, where
susieR fails by accident after the fit; an empty list without `L`; and `init_only`.

## Adaptive shrinkage regression

`mr_ash` and `mr_ash_rss` are susieR's `mr.ash` and `mr.ash.rss`: multiple regression with an
adaptive shrinkage prior, a mixture of normals whose proportions the fit estimates, from
individual data or from summary statistics. Their helpers keep susieR's names with underscores
for dots: `get_full_posterior`, `univar_order`, `absolute_order` and `path_order`, with `coef`
and `predict` as methods of the fit.

```python
fit = pysusie.mr_ash(X, y, verbose=False)
fit.beta, fit.pi, fit.coef()          # coefficients, mixture proportions, intercept first
fit.predict(X_new)                    # intercept + X_new @ beta
post = pysusie.get_full_posterior(fit)  # phi, m, s2: p by K
rss = pysusie.mr_ash_rss(bhat, shat, R, var_y, n, s0, w0, tol=1e-4)
```

Indices count from 0, in `update_order` and in the three orderings. `update_order="random"`
draws from Armadillo's generator, which susieR holds once per R process and `set.seed` does not
reach. The package holds one per Python process, so the k-th random-order fit of a fresh Python
process matches the k-th of a fresh R process, including after a call the package refuses
where susieR drew an order before it failed. `mr_ash_rss` leaves the caller's `w0` as it was,
where susieR overwrites it with the fitted weights. Some calls raise `NotImplementedError`. With
320 or more mixture components susieR sums the ELBO of `mr.ash.rss` across OpenMP threads, so
its value depends on the machine and `compute_ELBO=True` is refused there. Inputs that susieR
fails on by accident are refused too: an update order with a column `X` does not have, a string
other than `"random"`, `max_iter` below 1, `pi` of the wrong length, missing values, a constant
`y`, a standardized column without variance, a regularization path that no variable enters,
and any fit that comes out holding NaN. [`armadillo-gate.md`](gates/armadillo-gate.md)
gives the evidence.

## Reading a fit

Three of susieR's getters read a fit: `susie_get_posterior_samples` draws effects from the
posterior, `susie_get_cs_attainable` filters credible sets without an LD reference, and
`get_cs_correlation` reports how correlated the sets are:

```python
fit = pysusie.susie(X, y, L=10)
draws = pysusie.susie_get_posterior_samples(fit, 1000, seed=1)  # draws.b is p by 1000
sets = pysusie.susie_get_cs_attainable(fit, coverage=0.95)
corr = pysusie.get_cs_correlation(fit, X=X)
```

With `seed=k` the draws are susieR's after `set.seed(k)`, bit for bit: `rnorm` and `rmultinom`
are ports of R's, and the tests pin the position the random stream is left at. The fit option
`cs_extension_corr` adds to each credible set the variables that are nearly perfectly correlated
with one of its members.

The other getters take a fit too, under susieR's names: `coef`, `predict`, `susie_get_pip`,
`susie_get_cs`, `susie_get_posterior_mean`, `susie_get_posterior_sd`, `susie_get_lfsr`,
`susie_get_objective`, `susie_get_niter`, `susie_get_prior_variance`,
`susie_get_residual_variance` and `summary`, whose tables are susieR's with indices from 0.
`print_summary_susie(summary(fit))` prints the credible-set tables.
`coef` and `predict` also take an `mr_ash` fit. `susie_get_cs` takes `seed=k` for the variables it
samples when a set is larger than `n_purity`.

## Cross-trait analysis

`susie_post_outcome_configuration` reads the credible sets of several fits at once. Its
`"susiex"` method gives, for every tuple of sets with one set from each trait, the probability of
each pattern of active traits (SuSiEx). Its `"coloc_pairwise"` method gives coloc's H0 to H4
posteriors for every pair of sets of every pair of traits. Variants are matched by name when the
fits name them. `summary()` keeps the tuples and pairs with a signal, and printing it writes
susieR's tables, in colour when standard output is a terminal whose `TERM` is not `dumb`
and `NO_COLOR` is unset.

```python
t1, t2 = pysusie.susie(X, y1, L=10), pysusie.susie(X, y2, L=10)
out = pysusie.susie_post_outcome_configuration({"t1": t1, "t2": t2}, method="coloc_pairwise")
out.coloc_pairwise.pp               # one row per pair of sets: PP.H0 to PP.H4
print(out.summary(signal_only=False))
```

The tables match susieR bit for bit, and so does the printed text, with and without colour.
Some calls raise `NotImplementedError` where susieR stops by accident or returns NaN: SuSiEx on
two traits of one name, where susieR stops inside `data.frame()`; a credible set whose log Bayes
factors hold NaN or an infinity, or whose `alpha` row holds only NaN and 0; SuSiEx over 2^31 or
more tuples of sets; and a coloc pair whose H3 term would be the log of a negative number, where
susieR returns NaN posteriors for that pair. susieR's branches for `mvsusie` and
`mfsusie` fits, which other packages make, have no counterpart: the package has no such fit.
