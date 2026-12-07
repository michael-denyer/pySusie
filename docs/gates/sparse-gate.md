# Sparse gate

```bash
oracle/run.sh oracle/probes/sparse-gate/survey.R
oracle/run.sh oracle/probes/sparse-gate/orders.R
oracle/run.sh oracle/probes/sparse-gate/entry-points.R
oracle/probes/sparse-gate/disasm.sh > oracle/probes/sparse-gate/results/disasm.txt
oracle/m3/lanes.sh <corpus> <report> sparse-kernels
```

The results of the first four are committed under
[`oracle/probes/sparse-gate/results/`](../../oracle/probes/sparse-gate/results/). The last runs
the Rust kernels against the `sparse-kernels` slice. Every run is a linux/amd64 container under
Rosetta, so these are development numbers.

## Result

Tier A. Each routine that `susie()` reaches on a `dgCMatrix` adds in an order the port
reproduces, in double precision, and the port's kernels equal the oracle's bit for bit on all 114
cases of the `sparse-kernels` slice.

| R call on a `dgCMatrix` | Routine | Order and accumulator | Control that fails |
|---|---|---|---|
| `tcrossprod(X, t(b))` in `compute_Xb` | `R_sparse_matmult`, `dgCMatrix_dgeMatrix_matmult`, `cholmod_sdmult` | each row starts at `+0`; columns in order add `x[k] * (1 * b[j])` into row `i[k]`; double | columns in reverse: 50 of 99 matrices differ |
| `X %*% (t(M) / csd)` in `compute_MXt` | the same, one column of the right side at a time | as above | columns in reverse: 59 of 99 |
| `crossprod(y, X)` in `compute_Xty` | `cholmod_sdmult` transposed | each column sums `x[k] * y[i[k]]` in a double from `+0`, then `0 + 1 * sum` | long double accumulation: 46 of 99 |
| `colSums(X)` | `R_sparse_marginsum`, `sparse_marginsum`, `Csparse_colsum` | a double from `0.0` adds the stored entries in order | long double accumulation: 40 of 99 |
| `colMeans(X)`, with or without `na.rm` | `Csparse_colsum` | that sum divided by `nrow(X)` | the dense `colMeans`, which sums in long double, is a different target |
| `compute_colSds(X)` | susieR's `apply_nonzeros` and two `colMeans` | `sqrt((colMeans(X^2) - colMeans(X)^2) * n / (n - 1))` | in the slice: constant columns whose radicand rounds below 0 |

## Evidence, claim by claim

- **Which routine each call reaches.** The R-level dispatch is measured (`survey.R`: each method's
  body is one `.Call` of `R_sparse_matmult` or `R_sparse_marginsum`). The C call graph below
  those entry points rests on the disassembly (`disasm.sh`: `R_sparse_matmult` calls
  `cholmod_sdmult`, `sparse_marginsum` calls `Csparse_colsum`) and on reading the source of
  Matrix 1.7-4 (`src/matmult.c` `dgCMatrix_dgeMatrix_matmult`, `src/sparse.c`
  `Csparse_colsum`, `src/SuiteSparse/CHOLMOD/MatrixOps/t_cholmod_sdmult_worker.c`), which
  agree.
- **The order of additions.** Measured: plain-double loop models in the orders above equal the
  oracle bit for bit on 99 of 99 matrices of 50% to 99.9% zeros, with value families chosen to
  separate orders (`orders.R`). The source read agrees: `cholmod_sdmult` is called with
  `alpha = {1, 0}` and `beta = {0, 0}`, clears `Y`, and runs the loops above; `Csparse_colsum`
  uses `INCREMENT_REAL` (`x += y`) from `0.0` and `SCALE2_REAL` (`x /= count`).
- **No long double and no fused multiply-add.** Measured on the oracle's `Matrix.so` (SHA-256 as
  in `oracle/oracle.lock`): no x87 instruction and no `vfmadd` in any of the six routines,
  only `addsd`, `mulsd`, `subsd`, `divsd` and their packed forms. The source declares the
  accumulators `double` (`Real` in CHOLMOD's template).
- **The port equals the oracle.** Measured: `sparse-kernels` 114 of 114 from Rust
  (`oracle/m3/lanes.sh`), every output and the "NaNs produced" warnings of constant columns.

The Matrix source was read from `Matrix_1.7-4.tar.gz` from the CRAN archive (2,485,182 bytes,
MD5 `90d16aeed07c28708c94cb1b87a3bb40`, SHA-256
`7b131ecb6a21ff09a33691dac7bf8a7bc2eab9fd1dd09ef14856d74346eb4779`), read only and not built.
Its own `MD5` file matches all 1081 files it lists, and its `DESCRIPTION` (`Packaged`,
`Date/Publication`) equals the one installed in the oracle image. CRAN's published checksum of
the tarball was not fetched.

## The other sparse classes and inputs

| Input | What susieR does | Port | Evidence |
|---|---|---|---|
| `dgRMatrix` | converts to `dgCMatrix` for products; its column sums visit each column's rows in order | the same matrix in CSC (Python CSR) | measured, 99 of 99 equal to the `dgCMatrix` results; `class-dgRMatrix` case |
| `lgCMatrix` | products convert it to `d` with `TRUE = 1`; `colMeans` counts | values 1 and 0 | measured, 99 of 99; `class-lgCMatrix` case |
| `dgTMatrix` | `colMeans(X, na.rm = TRUE)` returns `Inf`, so `susie()` stops at `if (resid_var < 0)` | refused | measured on four seeds (`entry-points.R`) and `sparse-gaps/a-dgT`; the source shows why: `Tsparse_colsum` divides by a count array it allocates with `Matrix_Calloc` and never sets to `m` when the result is a vector |
| `ngCMatrix`, `dsCMatrix`, `ddiMatrix` | fail, or need a square `X` | no Python counterpart | measured (`survey.R`) |
| explicit zeros | kept as stored entries in every loop | kept | measured; cases with an explicit `0` and `-0` |
| unsorted or duplicated indices | `new()` and slot assignment fail Matrix's validity check | Python sorts unsorted indices on a copy (sorting adds nothing); refuses duplicates, which an R matrix cannot hold | measured for R (`survey.R`); duplicates rest on reading |
| a constant non-zero column | the one-pass variance can round below 0: NaN sd with "NaNs produced". `susie()` then stops at `if (resid_var < 0)`, or at `if (V <= 0)` under NIG; with a fixed residual variance it returns a fit whose objective is NaN | the kernels give the same values and warnings; the fit is refused | measured, 9 of 20 probed columns, and the fit under 12 option sets (`entry-points.R`); `constant-*` kernel cases and the `nan-sd-*` cases of `sparse-gaps` |
| one row | `n / (n - 1)` makes every one-pass sd NaN, and `susie()` stops at `if (resid_var < 0)` | refused | measured (`entry-points.R`); `sparse-gaps/a-one-row` |

A sparse fit is its own target: on the probe's 200 by 60 design, `susie()` on the sparse and the
dense form of one matrix differ by up to 1.7e-12 in `alpha` (measured, `entry-points.R`),
because the column means and sds come from other formulas.
