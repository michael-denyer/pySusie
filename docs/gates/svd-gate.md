# SVD gate

The gate asks one question: can a `dgesdd` built from source give the bits of R's `svd` on the
pinned oracle? It can. The result decides the tier of every path that reads a singular value
decomposition: tier A is reachable, with the Fortran vendored in
[`crates/susie-lapack`](../../crates/susie-lapack). The gate covers the routine; each feature
that calls it also passes its own corpus slices.

Every number below comes from a linux/amd64 container under Rosetta on Apple Silicon, so it is
a development result and not a verdict. Regenerate all of it with:

```bash
SUSIE_RS_MEMORY=3g oracle/probes/svd-gate/run-gate.sh
```

`SVD_GATE_SKIP_C=1` runs the Rust step alone, and `SVD_GATE_SKIP_GEN=1` reuses the dumps already in
the container.

The generator needs the larger container. At the usual 1500 MB the kernel killed it while the
unmappable-effects vignette decomposed a 1000 by 5000 matrix.

## What R calls

`La_library()` in the oracle image names `/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.0`,
the same Ubuntu `liblapack3 3.12.0-3build1.1` the [eigen gate](eigen-gate.md) found. `base::svd`
calls `La.svd`, which calls `La_svd` in R 4.5.2's `src/modules/lapack/Lapack.c`. `La_svd` copies
`x`, asks `DGESDD` for its workspace size, and calls it again with that size and an integer
workspace of `8 * min(n, p)`.

`La.svd` picks the job from `nu` and `nv`. When both are at most `min(n, p)` the job is `"S"`,
and `svd` drops the factor the caller did not ask for afterwards. susieR calls `svd(X)`,
`svd(X, nu = 0)` and `svd(L, nv = 0)`, so every call it makes is job `"S"`. The 15 traced calls
confirm it. The gate covers job `"S"` only. Jobs `"N"` and `"A"` take other branches of `dgesdd`
and are not checked.

## The sources

`dgesdd` and everything it calls are 78 files of LAPACK 3.12.0, found by compiling `dgesdd.f`
and following undefined symbols. Of these, 36 were already vendored for `dsyevr`, `xerbla.f` is
replaced by the C shim, and 41 are new. The two Fortran modules were vendored already. Each new
file is copied unmodified from the upstream 3.12.0 release, and the 74 files vendored before
this gate hash the same as that release. Ubuntu's six patches touch makefiles, tests and
documentation, and none of the 78 files.

The closure needs no new symbol from the Fortran runtime. It adds `pow` from libm and
`__powidf2` from libgcc to what `dsyevr` needed.

## The matrix set

[`gen.R`](../../oracle/probes/svd-gate/gen.R) builds 106 distinct matrices, with up to 2000
rows and up to 5000 columns, 19 of them with a dimension of 1000 or more:

- N3finemapping as susieR decomposes it: `X`, `scale(X)`, the low-rank factor of `cor(X)`, and
  windows of 200 and 400 columns with their transposes.
- Every `X` in `rss_mismatch_cases`, as given and standardized.
- Random matrices over the shapes that pick `dgesdd`'s branches, each with its transpose:
  orders 1 and 2, single rows and columns, orders at and around 25 where the small bidiagonal
  solver takes over, both sides of the crossover at `max(n, p) >= 11/6 min(n, p)` where the
  routine takes a QR or LQ factorization first (109, 110 and 111 by 60), and sizes up to
  2000 by 1001.
- Structured matrices: zero, identity, all ones, exact rank deficiency, duplicate and
  near-duplicate columns, condition number 1e16, clustered and equal singular values, an upper
  bidiagonal matrix, inputs scaled by 1e-300, 1e-200 and 1e200, which take the rescaling
  branch, and the factor `compute_eigen_decomposition` builds from a pivoted Cholesky of a
  rank-deficient `X'X`.
- 15 matrices captured by tracing `base::La.svd` while the unmappable-effects vignette and nine
  of susieR's test files run. They come from all four callers: `add_eigen_decomposition`,
  `compute_eigen_decomposition`, `eigen_from_X` and `precompute_omega_cache`.

R's own `svd` fails on one of them. On the 1000 by 1000 matrix with four clusters of near-equal
singular values, `La.svd` stops with `error code 1 from Lapack routine 'dgesdd'`. The matrix
stays in the set, and a build passes on it only when it returns the same code.

## Result

The eigen gate's [`container-gate.sh`](../../oracle/probes/eigen-gate/container-gate.sh)
compiles the vendored sources under each flag set, links
[`probe.c`](../../oracle/probes/svd-gate/probe.c), which makes `La_svd`'s call, and compares
the singular values, `u` and `vt` bit for bit with R's. The compiler is the image's gfortran
13.3.0. The tables are in [`results/`](../../oracle/probes/svd-gate/results).

| Variant | Build | Bit-identical matrices |
|---|---|---|
| A | the image's own `liblapack.so.3`, which checks the harness | 106 of 106 |
| B | Ubuntu's flags | 106 of 106 |
| Blto | Ubuntu's flags, linked with `-flto=auto` as the shared library was | 106 of 106 |
| V | `-O2 -frecursive -fPIC -ffp-contract=off`, the flags of `crates/susie-lapack` | 106 of 106 |
| O0 | `-O0` | 106 of 106 |
| O3v3 | `-O3 -march=x86-64-v3 -ffp-contract=off` | 106 of 106 |
| O2fma | `-O2 -march=x86-64-v3`, which lets the compiler fuse a multiply and an add | 8 of 106 |
| Rust | `rmath::svd` in `susie-core` through the `dgesdd_s` binding of `crates/susie-lapack`, built by cargo with V's flags | 106 of 106 |

The Rust step is the test `svd_gate` in `crates/susie-core/tests`. It compares the singular values,
`u` and `v`, which R's `svd` returns as `t(vt)`, bit for bit, and on `cluster_1000x1000` it
requires R's own message, `error code 1 from Lapack routine 'dgesdd'`. Its table is
[`result_rust.tsv`](../../oracle/probes/svd-gate/results/result_rust.tsv). The corpus slice `svd`
locks 44 cases of the same shapes and structures from seeded setup lines, the failing matrix among
them: its case replays `gen.R`'s stream from `set.seed(20261118)`, which gives the same bits.

The gate is B, Blto and V. A shows only that the harness calls the routine as R does, since it
is the library R itself loads.

## What the result supports

- **Tier A is reachable for `svd`.** The vendored Fortran reproduces R on every matrix,
  including the one where R fails.
- **The bits do not depend on the optimiser.** As for `dsyevr`, only contraction changes them,
  and with it 98 of 106 matrices differ.

## Limits

- Rosetta, not native x86_64.
- One compiler version.
- Job `"S"` only.
- The matrices are finite. R rejects NaN and Inf before the call.
