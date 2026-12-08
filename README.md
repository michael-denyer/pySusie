# pySusie

[![Release](https://img.shields.io/github/v/release/michael-denyer/pySusie)](https://github.com/michael-denyer/pySusie/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/pysusie-v2)](https://pypi.org/project/pySusie-v2/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24974327.svg)](https://doi.org/10.5281/zenodo.24974327)
[![CI](https://github.com/michael-denyer/pySusie/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/michael-denyer/pySusie/actions/workflows/ci.yml)
[![Native x86-64 validation](https://github.com/michael-denyer/pySusie/actions/workflows/native-probe.yml/badge.svg?branch=main)](https://github.com/michael-denyer/pySusie/actions/workflows/native-probe.yml)
[![macOS arm64 validation](https://github.com/michael-denyer/pySusie/actions/workflows/parity-macos.yml/badge.svg?branch=main)](https://github.com/michael-denyer/pySusie/actions/workflows/parity-macos.yml)
[![License: GPL-2.0-or-later](https://img.shields.io/badge/license-GPL--2.0--or--later-blue)](LICENSE)

A Rust port of [susieR](https://github.com/stephenslab/susieR) 2.0.0, the R implementation of SuSiE
and SuSiE-RSS fine-mapping (Zou et al. 2022, PLoS Genetics 18(7) e1010299), with a Python package
on top. The goal is output that is bit-identical to a pinned R oracle.

[Feature coverage and divergences](docs/susier-divergences.md) maps the susieR 2.0.0 API to Python and its tests,
[docs/golden-format.md](docs/golden-format.md) defines the golden cases the port is checked
against, and [docs/validation.md](docs/validation.md) describes the gates and lints that every
change passes.

## Build and install

The Python distribution is `pySusie-v2` and the import is `pysusie`. For CPython 3.10 or later
on macOS arm64 or manylinux 2.28 x86-64, install the package from PyPI.

```bash
python -m pip install pySusie-v2
```

You can also install the wheel for your platform directly. Find the wheels and SHA-256 checksums on the
[GitHub release page](https://github.com/michael-denyer/pySusie/releases/latest).
The name `pysusie` on PyPI belongs to a different project. Use a fresh environment if you installed
that project because both packages provide the same import. Install `'pySusie-v2[plot]'` to get the
optional plotting dependencies.
Python 3.11 or newer can install current Pillow versions for plotting.

Building from source requires Rust (pinned by `rust-toolchain.toml`),
[uv](https://docs.astral.sh/uv/), a C compiler and gfortran. Set
`SUSIE_LAPACK_FC` to use another Fortran compiler, and `CC` to use another C compiler.

On x86_64 Linux, `tools/wheel/build.sh` builds the sdist and the manylinux_2_28 wheel in a pinned
container, so the host needs only Docker and uv. The artifacts land in `out/wheels`:

```bash
tools/wheel/build.sh
```

```bash
uv pip install out/wheels/pysusie_v2-*-manylinux_2_28_x86_64.whl
```

On macOS arm64, `oracle/macos/wheel.sh` builds the wheel with CRAN's GNU Fortran 14.2.0 in
`/opt/gfortran` (see [The oracle](#the-oracle)). It then installs the wheel and the test
dependencies into a new environment:

```bash
oracle/macos/wheel.sh dist .venv-wheel
```

The script installs offline from uv's cache. When the cache lacks numpy, the install step fails
after the wheel is built, and `uv pip install dist/pysusie_v2-*-macosx_11_0_arm64.whl` into any
environment installs it instead.

On hosts with Xcode 27's linker (`ld-27106`), `ld` writes an extension that macOS refuses to load
with `mis-aligned LINKEDIT string pool`, so `uv run`, `uv build`, or `pip install .` outside
`wheel.sh` fail on `import pysusie`. `wheel.sh` sources `oracle/macos/build-env.sh`, which detects
`ld-27106` and links with `rust-lld` against an older SDK (default `MacOSX26.5.sdk`, override via
`SUSIE_MACOS_LINK_SDK`) instead.

## The Python package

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

`susie_rss_lambda` fits the LD-regularized likelihood, and `estimate_s_rss` and `kriging_rss` are
susieR's checks of z-scores against an LD matrix. All of them need the eigendecomposition of `R`,
which an `LD` object computes once and shares:

```python
ld = pysusie.LD(R)
s = pysusie.estimate_s_rss(z, ld, n=574)
flipped = pysusie.kriging_rss(z, ld, n=574, s=s).outliers  # possible allele flips
fit = pysusie.susie_rss(z, ld, n=574, R_mismatch="eb")
```

The decomposition is LAPACK 3.12.0's `dsyevr`, compiled from the Fortran sources in
[crates/susie-lapack](crates/susie-lapack) so that it matches R's `eigen()` bit for bit
([docs/gates/eigen-gate.md](docs/gates/eigen-gate.md)). Building the wheel therefore
needs gfortran and a C compiler; installing a built wheel needs neither.

`susie_rss_lambda` also takes the reference panel itself, a B by p factor matrix `X`, in place of
`R`. As susieR does, it standardizes the columns of `X`, decomposes it with LAPACK's `dgesdd`, which
matches R's `svd()` bit for bit ([docs/gates/svd-gate.md](docs/gates/svd-gate.md)), and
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

`estimate_residual_method="NIG"` is susieR's correction for small samples: it integrates the
residual variance out under an inverse-gamma prior instead of plugging in an estimate. It works in
`susie`, `susie_ss` and `susie_rss`, and the fit reports each effect's residual variance as `rv`:

```python
fit = pysusie.susie(X, y, L=1, estimate_residual_method="NIG")
```

It follows susieR where susieR overrides what was asked: the residual variance is estimated, the
prior variance is updated by EM, `tol` defaults to 1e-6, and a fit with `L > 1` converges on the
PIPs. The gamma functions it needs are ports of R's own, so the fit matches R bit for bit.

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
([`chol-solve-gate.md`](docs/gates/chol-solve-gate.md)). Some calls raise
`NotImplementedError`. In `susie_rss` susieR fails by accident with a low-rank `X`, with one
variable, with the NIG method, and when its moment update leaves the residual variance at 0, which
`n + 1 < p` or a missing `n` brings; with NIG or one variable `susie_ss` fails too. With `R_finite` or
`R_mismatch` the finite-reference inflation enters the SuSiE-inf regression as it does in
susieR. `susie_trendfilter` with SuSiE-inf is refused: susieR decomposes the all-zero
placeholder of its trend-filtering `X`, not the basis the fit uses.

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
matrix bit for bit ([`sparse-gate.md`](docs/gates/sparse-gate.md)). It need not match the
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
([`potrf-gate.md`](docs/gates/potrf-gate.md)). Some calls raise `NotImplementedError`: a
list with the NIG method or `unmappable_effects="inf"`, and a list of factor matrices with
`"ash"`, where susieR fails by accident; factor matrices with fewer rows in all than variables
together with `maf`, `null_weight` or a missing z-score, and one such panel with `R_mismatch` and
`maf` or `null_weight`, where susieR fails by accident; one panel with `verbose=True`, where
susieR fails by accident after the fit; an empty list without `L`; and `init_only`.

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
and any fit that comes out holding NaN. [`armadillo-gate.md`](docs/gates/armadillo-gate.md)
gives the evidence.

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

The checkout's `susie_parity` harness runs golden cases through the installed package and
compares them with the oracle. With a wheel built using the `parity-harness` Cargo feature, run
`PYTHONPATH=tools/parity_py python -m susie_parity --corpus <slice-dir>` from the repository root.
`oracle/python/lanes.sh <corpus-dir> <report-dir>` builds that wheel in the x86_64 test container
and runs the Python tests and every parity lane. On macOS, pass `--parity` to
`oracle/macos/wheel.sh <dist> <venv>` before running the Python tests or parity lanes.

## The oracle

The oracle is R 4.5.2 on x86_64 Linux with reference BLAS and LAPACK and susieR at commit
`4134b03`, built by [oracle/Dockerfile](oracle/Dockerfile). `oracle/run.sh <script.R>` runs an R
script inside it.

The macOS arm64 oracle is CRAN's R 4.5.2 for arm64 with its reference BLAS, pinned by
[oracle/macos/oracle.lock](oracle/macos/oracle.lock). `oracle/macos/setup.sh` builds its package
library and susieR `4134b03`, `oracle/macos/run.sh <script.R>` runs an R script against it, and
`oracle/macos/rref.sh` refuses another R or BLAS. Its LAPACK is 3.12.1, so the macOS build
compiles R's 3.12.1 routines from `crates/susie-lapack/fortran-macos`, with CRAN's GNU Fortran
14.2.0 from `gfortran-14.2-universal.pkg` (mac.r-project.org/tools), which installs in
`/opt/gfortran`. `oracle/macos/wheel.sh <dist> <venv>` builds and installs the wheel,
`oracle/macos/lanes.sh <corpus> <venv> <report>` runs the Rust and Python lanes against a corpus
the macOS oracle generated, and `oracle/macos/perf.sh` times `susie_rss` against it.

## Reproduce the evidence

```bash
tools/reproduce.sh
```

The script rebuilds the oracle image, checks it against `oracle/oracle.lock`, reruns the native
kernel probe (80-bit sums, reference BLAS, Brent), and regenerates the committed fixture and all
four corpus slice groups (`m1`, `m2a`, `m2b`, `m3`), which must match their locks byte for byte. [docs/corpus.md](docs/corpus.md)
describes the corpus. Each oracle container is capped at `SUSIE_ORACLE_MEMORY` (default `1500m`).
It needs Docker. On
Apple Silicon it runs the x86_64 parts under Rosetta, which is fine for development but is not a
verdict. Verdicts run on native x86_64 in CI.

## License

GPL-2.0-or-later. [NOTICE](NOTICE) holds the notice of each project the port follows or vendors:

- susieR, under BSD-3-Clause;
- the vendored LAPACK sources, under the modified BSD licence;
- mixsqp, under MIT;
- R, Rfast and matrixStats;
- Armadillo (Apache-2.0), libstdc++ (GPL-3.0 with the GCC Runtime Library Exception), Matrix
  (GPL-3.0) and Matrix's bundled CHOLMOD (GPL-2.0-or-later).

[licenses](licenses) holds the Apache-2.0, GPL-3.0, GCC exception, and LAPACK license texts.
