# Kernel gate: pivoted Cholesky, solve and logSumExp

SuSiE-inf (`unmappable_effects = "inf"`) calls three kernels that no earlier gate covered:
`chol(XtX, pivot = TRUE, tol = -1)` in `compute_eigen_decomposition`, the 2 by 2 `solve(A, x)` in
`mom_unmappable`, and `matrixStats::logSumExp` in the prior-variance objective. The gate asks
whether each can give the bits of the pinned oracle. Each can: tier A is reachable for all three.
The gate covers the kernels. The `inf` fits still have to pass their own corpus.

Every number below comes from a linux/amd64 container under Rosetta on Apple Silicon, so it is a
development result and not a verdict. Regenerate all of it with:

```bash
oracle/probes/chol-solve-gate/run-gate.sh
```

`CHOL_SOLVE_GATE_SKIP_C=1` runs the Rust step alone, and `CHOL_SOLVE_GATE_SKIP_GEN=1` reuses the
dumps already in the container. The run fits in the usual 1500 MB container.

## What R calls

`chol.default` calls `La_chol` in R 4.5.2's `src/modules/lapack/Lapack.c`. With `pivot = TRUE`,
`La_chol` copies `x`, zeroes its lower triangle, and calls `DPSTRF("U", ...)` with `tol` and a
work array of `2 n`. A positive `INFO` means a rank below the order: R warns with
`the matrix is either rank-deficient or not positive definite` and returns the whole matrix,
with the trailing block `dpstrf` left as it was, and the attributes `pivot` and `rank`. R checks
neither symmetry nor finiteness. In branch (b) of `compute_eigen_decomposition` the matrix is
`X'X` with `n + 1 < p`, so the rank is always below the order and every such fit warns. The trace
of five `inf` fits shows the warning reaching the caller of `susie_ss` and `susie_rss`.

`solve.default` calls `La_solve`. It copies `a`, calls `DGESV`, and stops with
`Lapack routine dgesv: system is exactly singular: U[i,i] = 0` on a positive `INFO`. Unless a
factor is not finite or `tol` is not positive, it then calls `DLANGE("1")` on the original `a` and
`DGECON("1")` on the factors, with the pivot vector as the integer workspace, and stops with
`system is computationally singular: reciprocal condition number = %g` below `tol`, which
`solve.default` sets to `.Machine$double.eps`. `rcond(a)` takes the same route (`DGETRF`, which
`DGESV` calls, then `DLANGE` and `DGECON`), so its bits are the ones `La_solve` compares.

The LAPACK is the one the [eigen gate](eigen-gate.md) found, Ubuntu's `liblapack3`
3.12.0-3build1.1.

`matrixStats::logSumExp(lx)` calls `logSumExp_double` of matrixStats 1.5.0, the version in the
oracle. The C template declares its accumulator `LDOUBLE`, which is `long double` only when
`HAVE_LONG_DOUBLE` is defined as the package compiles. In the oracle's
`/usr/local/lib/R/site-library/matrixStats/libs/matrixStats.so` it was not.
`objdump -d` of `logSumExp_double` (0xcf90 to 0xd6a0) has no x87 instruction. It adds with
`addsd`, and it calls the system `exp` and `log1p`. So the sum is a double. The maximum is the
first of its occurrences and is skipped by index, every other term adds `exp(x - max)` in index
order, and the result is `max + log1p(sum)`. Length 0 gives `-Inf`. Length 1 returns the value
itself, a NaN's payload included. With two or more values, any NaN gives `NA_real_`, a maximum of
`Inf` gives `Inf`, and one of `-Inf` gives `-Inf`.

## The sources

`dpstrf`, `dgesv`, `dlange` and `dgecon` and everything they call are 33 files of LAPACK 3.12.0
and its two Fortran modules, found by compiling each and following undefined symbols
([`closure.sh`](../../oracle/probes/chol-solve-gate/closure.sh) over the release's source tree). Of the 33, 17 were vendored already, `xerbla.f`
is replaced by the C shim, and 15 are new: BLAS `dasum`, `dsyrk`, `dtrsm` and `dtrsv`,
and LAPACK `dgecon`, `dgesv`, `dgetrf`, `dgetrf2`, `dgetrs`, `dlacn2`, `dlaswp`, `dlatrs`, `dpstf2`,
`dpstrf` and `drscl`. Each is copied unmodified from the upstream v3.12.0 release, whose tarball
also holds the 115 files vendored before this gate unchanged. gfortran inlines `MAXLOC` at `-O2`
and at `-O0`. The only new runtime symbol is `lround` from libm, in `dlacn2` at `-O0`.

## The input set

[`gen.R`](../../oracle/probes/chol-solve-gate/gen.R) builds the inputs and dumps each with R's
result. Two generations gave byte-identical manifests, the md5 of every input included.

- `chol(pivot = TRUE)`: 79 matrices of order 1 to 1001. They include `X'X` of normal matrices with
  `n + 1 < p`, raw and standardized, on both sides of `dpstrf`'s block size of 64 (orders 63, 64,
  65, 128, 129 and 200, ranks 63, 64, 65, 127, 128 and 129), and N3finemapping's `X'X`,
  standardized `X'X` and `cor(X)` at order 1001. They also include full-rank matrices up to
  order 300, zeros (rank 0), ones, tied diagonals, duplicate and near-duplicate columns, scales
  of 1e-300 and 1e200, negative and indefinite matrices, NaN and infinite entries, an asymmetric
  input, and `tol` of 0, 1e-8 and 10. The four traced inputs come from `susie_ss` and
  `susie_rss` fits with `inf`. R warns on 66 of the 79.
- `solve`: 160 systems of order 1 to 200, 73 of them traced from `inf` fits and susieR's tests,
  all 2 by 2. The others are random and moment-shaped 2 by 2 systems, exactly singular and
  near-singular systems on both sides of `tol`, NaN and infinite entries in `a` and `b`, `tol` of
  0 and 0.5, and orders 3 to 200 with one and three right-hand sides. R stops on 15: 4 exactly
  and 11 computationally singular.
- `logSumExp`: 1430 vectors of length 0 to 100000, 1371 traced from `inf` fits and susieR's
  tests. The fixed ones cover the edges above, ties, `-Inf`, values past `exp`'s range, and long
  vectors close to their maximum, where the accumulator's precision shows.

The traced inputs come from `trace()` on `chol.default`, `solve.default` and `logSumExp` while
five `inf` fits on N3finemapping and five of susieR's test files run, under a stand-in for
testthat (not in the image). Two of the fits, `susie_rss` on N3finemapping's `cor(X)` with
`n = 574` and on a 200-variable window with `n = 100`, stop in susieR with
`missing value where TRUE/FALSE needed`. Their kernel inputs before the stop are in the set.

## Result

The eigen gate's [`container-gate.sh`](../../oracle/probes/eigen-gate/container-gate.sh) compiles
the vendored sources under each flag set and links
[`probe.c`](../../oracle/probes/chol-solve-gate/probe.c), which makes `La_chol`'s and
`La_solve`'s calls. The probe compares the factor, pivot, rank and warning, and the solution,
`rcond` and the stop, bit for bit with R's. The compiler is the image's gfortran 13.3.0. The tables
are in [`results/`](../../oracle/probes/chol-solve-gate/results).

| Variant | Build | `chol` | `solve` |
|---|---|---|---|
| A | the image's own `liblapack.so.3`, which checks the harness | 79 of 79 | 160 of 160 |
| B | Ubuntu's flags | 79 of 79 | 160 of 160 |
| Blto | Ubuntu's flags, linked with `-flto=auto` | 79 of 79 | 160 of 160 |
| V | `-O2 -frecursive -fPIC -ffp-contract=off`, the flags of `crates/susie-lapack` | 79 of 79 | 160 of 160 |
| O0 | `-O0` | 79 of 79 | 160 of 160 |
| O3v3 | `-O3 -march=x86-64-v3 -ffp-contract=off` | 79 of 79 | 160 of 160 |
| O2fma | `-O2 -march=x86-64-v3`, which lets the compiler fuse a multiply and an add (392 fused instructions) | 25 of 79 | 70 of 160 |
| Rust | `rmath::chol_pivot` and `rmath::solve` through `susie-lapack`, built by cargo with V's flags | 79 of 79 | 160 of 160 |

The Rust step is the test `chol_solve_gate` in `crates/susie-core/tests`. For `solve` it also
requires R's stop message word for word, the `%g` of the reciprocal condition number included.

For `logSumExp` the Rust step is the gate itself, since the routine is matrixStats' C and not
LAPACK. `rmath::logsumexp::log_sum_exp` matches 1430 of 1430 vectors bit for bit. The control
accumulates in x87 `long double`, which is what the C source gives when `HAVE_LONG_DOUBLE` is
defined. It matches 950 of 1430, so the set tells the two accumulators apart.

## What the result supports

- **Tier A is reachable for all three kernels.** The vendored Fortran reproduces R's pivoted
  Cholesky and `solve`, warnings and stops included, and the port of `logSumExp` reproduces
  matrixStats.
- **The LAPACK bits do not depend on the optimiser.** Only contraction changes them, as for
  `dsyevr` and `dgesdd`.
- **logSumExp depends on how matrixStats was built.** A matrixStats compiled with
  `HAVE_LONG_DOUBLE` would differ on a third of the set. The port follows the oracle's build.

## Limits

- Rosetta, not native x86_64.
- One compiler version.
- `chol` with `pivot = TRUE` only; `pivot = FALSE` is `dpotrf`, which `rmath::lapack` ports.
- `solve` with a double `a`. `La_solve` also takes an integer or logical `a` and coerces it, which
  the harness, reading doubles, does not reach.
- susieR solves only 2 by 2 systems. The gate goes to order 200, which takes `dgetrf`'s blocked
  path, and no further.
- `logSumExp` with its default arguments only (`idxs = NULL`, `na.rm = FALSE`).
