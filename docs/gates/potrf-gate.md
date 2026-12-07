# The potrf gate: blocked Cholesky, cov2cor and safe_cov2cor

Multi-panel `susie_rss` calls R's `chol`, `backsolve`, `cov2cor` and susieR's `safe_cov2cor` on
matrices of order `p`, or of the joint rank `r` of the panels. The port's `chol` and `chol2inv`
covered only orders up to 64, where LAPACK takes its unblocked route. This gate vendors the blocked
route and compares every kernel bit for bit against the oracle.

Run it with:

```bash
oracle/probes/potrf-gate/run-gate.sh
```

`POTRF_GATE_SKIP_C=1` runs the Rust step alone, and `POTRF_GATE_SKIP_GEN=1` reuses the dumps
already in the container. The run fits in the usual 1500 MB container. Tables are in
[`results/`](../../oracle/probes/potrf-gate/results).

## Verdict

Every vendored build matches R on every input, and so does the port.

| Kernel | Inputs | Orders | R stops or warns | A, B, Blto, V, O0, O3v3 | Rust | O2fma control |
|---|---|---|---|---|---|---|
| `chol` | 521 | 1 to 1025 | 21 stops | 521 | 521 | 521 |
| `chol2inv` | 321 | 1 to 1025 | 4 stops | 321 | 321 | 161 |
| `backsolve` | 726 | 1 to 1025 | 4 stops | 726 | 726 | 383 |
| `cov2cor`, `safe_cov2cor` | 247 | 1 to 1025 | 6 warnings | not run (R code) | 247 | not run |

The contraction control, built with `-march=x86-64-v3` and the default `-ffp-contract=fast`, has
392 fused multiply-add instructions and changes `chol2inv` and `backsolve`, so the set tells
contraction apart on those two. It does not change `chol`. `dpotrf('U')` reaches `dsyrk('U', 'T')`,
`dgemm('T', 'N')` and `dtrsm('L', 'U', 'T', 'N')`, and the result says the compiler fused no
operation on those branches. The assembly was not read branch by branch to confirm it. The
vendored build compiles with `-ffp-contract=off` in any case, and its variant V matches.

The route control is the one `chol` has. Every build also factors each input that R factors with
the unblocked `dpotrf2` at every order, which is `DPOTRF`'s route only up to order 64. In each
build it matches all 253 factors up to order 64 and 4 of the 247 above, so the set tells the
blocked route from the unblocked one. `run-gate.sh` fails when the control does not separate them.

## What R calls

`chol.default` calls `La_chol` in R 4.5.2's `src/modules/lapack/Lapack.c`. With `pivot = FALSE`,
`La_chol` copies `x`, zeroes its lower triangle and calls `DPOTRF("U", ...)`. A positive `INFO`
stops with `the leading minor of order %d is not positive`. `chol2inv` calls `La_chol2inv`, which
copies the upper triangle of the first `size` columns into a new matrix, calls `DPOTRI("U", ...)`,
stops with `element (%d, %d) is zero, so the inverse cannot be computed` on a positive `INFO`, and
fills the lower triangle from the upper. `backsolve` calls `do_backsolve` in `src/main/array.c`.
That stops with `singular matrix in 'backsolve'. First zero in diagonal [%d]` on a zero among the
first `k` diagonal entries, copies the first `k` rows of each column of `x`, and calls
`DTRSM("L", upper ? "U" : "L", transpose ? "T" : "N", "N", ...)` of reference BLAS.

`ILAENV(1, ...)` gives 64 for `DPOTRF`, `DTRTRI` and `DLAUUM`. Orders up to 64 take `DPOTRF2`,
`DTRTI2` and `DLAUU2`. Larger orders take the blocked loops over `DSYRK`, `DGEMM`, `DTRSM` and
`DTRMM`, with a partial last block except at multiples of 64. Reference `DTRSM` has no blocking.

`cov2cor` is R code in package stats. It computes `Is <- sqrt(1 / D)` on the positive diagonal
entries of `V` and NaN on the others, warns
`diag(V) had non-positive or NA entries; the non-finite result may be dubious` when any entry is
not positive, is NA or gives a non-finite `Is`, and returns `Is * V * rep(Is, each = p)`, which is
`(Is[i] * V[i, j]) * Is[j]`, with a unit diagonal. An infinite variance gives `Is = 0` and no
warning. susieR's `safe_cov2cor` divides by `sqrt(diag(V))` instead, keeps 0 for a zero variance,
and computes `(V[j, i] * d_inv[j]) * d_inv[i]` at `(i, j)`. The operation orders differ, so the
port keeps both.

## The sources

`dpotrf` and `dpotri` and everything they call are 22 files of LAPACK 3.12.0, found with the
chol-solve gate's [`closure.sh`](../../oracle/probes/chol-solve-gate/closure.sh). Of the 22, 14 were
vendored already, `xerbla.f` is replaced by the C shim, and 7 are new: `dpotrf`, `dpotrf2`,
`dpotri`, `dtrtri`, `dtrti2`, `dlauum` and `dlauu2`. Each is copied unmodified from the upstream
v3.12.0 release. `rmath::lapack::chol` and `chol2inv` call them through `susie-lapack` at every
order, replacing the Rust port of the unblocked route and its refusal above order 64.
`backsolve` stays on the Rust port of reference `dtrsm`.

## The inputs

[`gen.R`](../../oracle/probes/potrf-gate/gen.R) builds them in two parts.

- Fixed. Orders 1, 2, 3, 5, 10, 31 to 33, 63 to 65, and `64 k - 1`, `64 k` and `64 k + 1` for
  `k` from 2 to 16, so both sides of every block boundary up to 1025. At each order, a
  cross-product, its correlation matrix, and `0.7 R + I / 999`, the `S_r` of `safe_pd_decomp`.
  `chol2inv` gets their factors and a factor with a filled lower triangle, and `backsolve` gets
  vectors and seven-column matrices of right-hand sides, upper and lower, transposed and not.
  The stops have a negative, zero, NaN or infinite pivot placed in the first block, on boundaries
  64, 65, 128, 129, 192 and 193, and inside later blocks up to order 1025, plus rank-deficient and
  non-symmetric inputs. `cov2cor` gets standardized panels, covariances, a constant column and
  zero, negative, NaN, NA and infinite variances, each also through `safe_cov2cor`.
- Traced. The first 150 calls of each kernel per source while susieR fits the `rss_mismatch`
  vignette's `multi_panel` case (with and without `R_mismatch`), two-panel `X` lists below and
  above the joint rank `p`, and three `R` panels, and while `test_susie_rss_multi_panel.R`,
  `test_ss_mixture_methods.R` and `test_rss_utils.R` run. 330 `chol`, 150 `chol2inv`, 386
  `backsolve` and 64 `cov2cor` inputs come from there.
