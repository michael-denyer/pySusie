# Eigen gate

The gate asks one question: can a `dsyevr` built from source give the bits of R's
`eigen(symmetric = TRUE)` on the pinned oracle? It can. The result decides the tier of every
path that reads an eigendecomposition: tier A, with the Fortran vendored as
[`crates/susie-lapack`](../../crates/susie-lapack).

Every number below comes from a linux/amd64 container under Rosetta on Apple Silicon, so it is
a development result and not a verdict. Regenerate all of it with:

```bash
oracle/probes/eigen-gate/run-gate.sh
```

`EIGEN_GATE_SKIP_C=1` runs the Rust step alone, and `EIGEN_GATE_SKIP_GEN=1` reuses the dumps
already in the container.

## What R calls

`La_library()` in the oracle image names `/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.0`
and `La_version()` returns `3.12.0`. That file belongs to Ubuntu's `liblapack3 3.12.0-3build1.1`,
and the BLAS it calls is `libblas3` from the same source package. R's own bundled LAPACK is not
in use: the oracle image swaps OpenBLAS for Ubuntu's reference BLAS and LAPACK, and R's
`modules/lapack.so` links both dynamically. Ubuntu built the package with gfortran 13.2.0 and
`-O2 -frecursive` plus hardening and link-time optimisation flags.

`base::eigen` calls `La_rs`, which calls `DSYEVR('V', 'A', 'L', ...)` with `abstol = 0` after a
workspace query. `eigen` then reverses LAPACK's ascending order.

## The sources

`dsyevr` and everything it calls are 75 files of the source package: 58 under `SRC` (56 LAPACK
routines and the two modules they use), 16 reference BLAS routines, and `INSTALL/dlamch.f`. The closure was found by compiling
`dsyevr.f` and following undefined symbols. No Debian patch touches any of these files, and
each one hashes the same as its copy in the upstream LAPACK 3.12.0 release, so the vendored
files are upstream's. `xerbla.f` is the one file not vendored: it needs Fortran I/O, and a C
shim replaces it.

## The matrix set

[`gen.R`](../../oracle/probes/eigen-gate/gen.R) builds 488 distinct symmetric matrices with
orders from 1 to 1001, 13 of them at 1000 or above:

- Every LD matrix in `rss_mismatch_cases`, `cor(X)` of N3finemapping at p = 1001, and a
  200-column window of it.
- Random matrices: well-conditioned, rank-deficient correlations with fewer rows than columns,
  and near-singular correlations with one near-duplicate column, at p = 50, 200 and 1001.
- Matrices that steer `dsyevr` down its other branches: orders 1 and 2, the zero matrix, the
  identity, exact multiplicities (equicorrelation, all ones, perfectly correlated blocks of
  rank 40 at p = 1000), clustered eigenvalues, condition number 1e16, an indefinite matrix, a
  Wilkinson tridiagonal, AR(1) correlations up to rho = 0.9999 at p = 1000, and inputs scaled
  by 1e-300, 1e-200 and 1e200, which take the routine's rescaling branch.
- 430 matrices captured by tracing `base::eigen` while the rss_mismatch vignette and seven of
  susieR's test files run, which includes the internal matrices susieR decomposes itself.

## Result

[`container-gate.sh`](../../oracle/probes/eigen-gate/container-gate.sh) compiles the vendored
sources under each flag set, links [`probe.c`](../../oracle/probes/eigen-gate/probe.c), which
makes `La_rs`'s call, and compares eigenvalues and eigenvectors bit for bit with R's. The
compiler is the image's gfortran 13.3.0. The tables are in
[`results/`](../../oracle/probes/eigen-gate/results).

| Variant | Build | Bit-identical matrices |
|---|---|---|
| A | the image's own `liblapack.so.3`, which checks the harness | 488 of 488 |
| B | Ubuntu's flags | 488 of 488 |
| Blto | Ubuntu's flags, linked with `-flto=auto` as the shared library was | 488 of 488 |
| V | `-O2 -frecursive -fPIC -ffp-contract=off`, the flags of `crates/susie-lapack` | 488 of 488 |
| O0 | `-O0` | 488 of 488 |
| O3v3 | `-O3 -march=x86-64-v3 -ffp-contract=off` | 488 of 488 |
| O2fma | `-O2 -march=x86-64-v3`, which lets the compiler fuse a multiply and an add | 37 of 488 |
| Rust | `susie_core::rmath::eigen::eigen_symmetric` through `crates/susie-lapack` | 488 of 488 |

The gate is B, Blto and V. A shows only that the harness calls the routine as R does, since it
is the library R itself loads.

## What the result supports

- **Tier A for `eigen`.** The vendored Fortran reproduces R on every matrix, through the same
  Rust function the port calls.
- **The bits do not depend on the optimiser.** No optimisation, `-O2`, `-O3` with AVX2 vectors
  and link-time optimisation all agree, so a wheel built with another gfortran should keep
  them. Only gfortran 13.3.0 was run; other versions are an inference from this.
- **Contraction is the one thing that changes them.** With fused multiply-add allowed, 451 of
  488 matrices differ. `-ffp-contract=off` is therefore part of the build, and it is what a
  target with FMA in its baseline, such as arm64, depends on.

## What a wheel links

The closure needs three symbols beyond libm. `_gfortran_concat_string` builds `ILAENV`'s option
string in `dormql`, `dormqr` and `dormtr`, `_gfortran_compare_string` compares routine names in
`ILAENV` when the compiler does not inline the comparison, as at `-O0`, and `xerbla_` is
LAPACK's error handler. [`shim/runtime.c`](../../crates/susie-lapack/shim/runtime.c) defines
all three with hidden visibility, so the static library links without libgfortran and exports
none of them from the Python extension. Building the wheel, or installing from an sdist, needs gfortran and a C
compiler. Installing a wheel needs neither.

## Limits

- Rosetta, not native x86_64.
- One compiler version.
- The matrices are finite. R rejects NaN and Inf before the call, and so does the port.
