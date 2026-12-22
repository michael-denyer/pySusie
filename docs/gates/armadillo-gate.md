# Armadillo gate

The gate asks whether the port can give the bits of susieR's compiled `mr.ash` code on the
pinned oracle. That code is `caisa_cpp` and `mr_ash_rss_cpp` in `src/caisa.cpp`,
`src/mr_ash.h` and `src/mr_ash_rss.h`, written against Armadillo 14.2.2 as cpp11armadillo ships
it, plus `random_order`, which `update.order = "random"` calls. The port reproduces all three,
with one exception. With 320 or more mixture components, `mr_ash_rss_cpp` computes its ELBO with
a sum whose value depends on the OpenMP thread count, so that option is refused. Everything else
is tier A, in [`crates/susie-core/src/mrash/`](../../crates/susie-core/src/mrash) and
[`crates/susie-core/src/rmath/arma.rs`](../../crates/susie-core/src/rmath/arma.rs).

Every number below comes from a linux/amd64 container under Rosetta on Apple Silicon, so it is
a development result and not a verdict. Regenerate all of it with:

```bash
oracle/probes/armadillo-gate/run-gate.sh
```

[`summary.txt`](../../oracle/probes/armadillo-gate/results/summary.txt) has one line per
question.

## What the oracle runs

`susieR.so` is built by g++ 13.3.0 with `-O2 -march=x86-64 -fopenmp -fpic` and R's hardening
flags. `DW_AT_producer` in its debug information records this. It holds no fused multiply-add
and no AVX instruction. It imports three BLAS routines, `ddot_`, `dgemv_` and `dnrm2_`, and no
LAPACK. Ubuntu's reference `libblas3` provides them, the same library the eigen gate reads. The
only libm calls are `exp`, `log` and `sqrt`. `pow(x, 2)` in the source is a multiplication in the
binary. Armadillo's configuration defines `ARMA_USE_BLAS` and `ARMA_USE_OPENMP` (through
`-fopenmp`) and leaves `ARMA_RNG_ALT` undefined.

Armadillo branches on size. The port follows each branch, and the cases sit on both sides of
each threshold.

| Operation | Armadillo 14.2.2 | Port |
|---|---|---|
| `dot(a, b)` of two vectors | its own loop with two accumulators (even and odd indices) up to 32 elements, BLAS `ddot` above | `arma::dot` |
| `sum(x)`, `accu(x)` | two accumulators, or the OpenMP sum below | `arma::accumulate`, `arma::pairwise` |
| `norm(x, 2)` of a vector in memory | BLAS `dnrm2`, then a scaled loop when that is 0 or not finite | `arma::norm2` |
| `norm(a - b, 2)` | two accumulators over the expression, then the scaled loop | `arma::norm2_diff` |
| `A * x`, `A.t() * x` | its own loop for a square matrix of at most 4 rows, BLAS `dgemv` otherwise | `arma::gemv` |
| `x.t() * A * x` | `(x.t() * A)` first, as both orders cost the same storage | `arma::quad_form` |
| an element-wise `exp`, `log`, `sqrt` of 320 or more elements | split across OpenMP threads, each element computed once | the same values in one pass |
| `accu` of such an expression | partial sums per thread, then their sum | refused, see below |
| `randperm(n)` | `std::mt19937_64` from seed 5489, `randi<int>` scaled to `INT_MAX`, then libstdc++'s `std::sort`, which is not stable | `rng::ArmaRng` |

The port does not repeat work the result does not depend on. It takes the logarithms of a
coefficient's prior once rather than every sweep, and it updates the residuals of a coordinate
in one pass rather than two, with each element taking both updates in their order. The values
and the order of every sum are the same as in the C++ code.

## The cases

[`mrash-kernels`](../../oracle/cases/m3/mrash-kernels.json) has 95 cases that call susieR's
compiled functions directly:

- **`caisa_cpp`.** `n` from 5 to 100, either side of 32. `K` either side of 32 and of 320. `p` from
  1 to 330. Both residual-variance methods, with and without the two updates. A minimum sweep
  count. A loose tolerance and none, so that the fit ends on the norm test, on a rising
  objective, or at the last sweep. Correlated designs. A zero response, where both norms take
  Armadillo's zero branch. Inputs of 1e±80 and more, where the squared differences overflow or
  underflow and the scaled norm takes over. Given starting weights and coefficients. Update
  orders that repeat columns.
- **`mr_ash_rss_cpp`.** `p` from 1 to 330, across 4, 32 and 320. `K` up to 319 with the ELBO and
  to 400 without it. With and without `shat`. A finite or infinite `var_y`. `standardize`. A
  start from given coefficients. Each update switched off. One or two iterations. A large `n`.
  Mixture variances without a zero.
- **`random_order`.** Run in a fresh R process. Lengths 1 to 1,000,000: below `std::sort`'s
  insertion threshold of 16, above it, and with the some two hundred equal draws that a million
  values out of 2^31 bring. Also runs after earlier calls in the same process.

The Rust lane matches **95 of 95** bit for bit
([`rust.txt`](../../oracle/probes/armadillo-gate/results/rust.txt)).

## Compiler contraction

A rebuild of susieR from the oracle's own source tree, with the installed flags, gives the same
bits as the installed library on all 117 outputs of
[`digest.R`](../../oracle/probes/armadillo-gate/digest.R). The control is
`-march=x86-64-v3`, which lets g++ fuse multiplies and adds. It produces 129 fused
instructions and changes 85 of the 117 outputs. `-O3 -march=x86-64-v3 -ffp-contract=off` changes
none. `-O0` changes 12, all in `mr_ash_rss_cpp`, because at `-O0` g++ does not fold `pow(x, 2)`
and calls glibc's `pow`, which is not always correctly rounded. The installed library is the
`-O2` build, and the port multiplies, as it does.

## OpenMP

`GOMP_parallel` is called from seven functions. All are Armadillo's element-wise loops of
`exp`, `log` and `sqrt`, standing alone or inlined into `updatebetaj`, `softmax_rss` and
`bayes_mix_sufficient`
([`shared-library.txt`](../../oracle/probes/armadillo-gate/results/shared-library.txt)). Each
splits a vector of 320 elements or more across `min(8, omp_get_max_threads())` threads. An
element-wise loop gives the same bits for any split.

One of those loops is a reduction. `logbf = u + log(sum(w0 % exp(logbf_k - u)))` in
`bayes_mix_sufficient` adds per-thread partial sums. With 320 or more mixture components, the ELBO
and `varobj` of `mr_ash_rss_cpp` change between 1, 2, 3, 4 and 8 threads, while ten more runs at
4 threads equal the first. The value is fixed for a given thread count, but the count is the
machine's: R does not set it, and the Linux test VM gave the oracle 4 processors. `mr.ash.rss` with 320 or
more components and `compute_ELBO = TRUE` raises `NotImplementedError` and names this. Without
the ELBO the fit is tier A, and `caisa_cpp` has no reduction across threads at any size.

## The random order

Armadillo keeps one `std::mt19937_64` per thread, seeded with the engine's default 5489 for the
first thread. R's main thread is the only one that draws. `set.seed` does not reach it, so the
stream depends on how many values the R process drew before. A fresh process gives the same
orders every time, and the cases run each call in one
([`oracle/R/mrash.R`](../../oracle/R/mrash.R)). The port's generator starts as a fresh process
does. Python holds one per process, so the k-th random-order fit of a fresh Python process
matches the k-th of a fresh R process when the earlier calls drew the same counts.

## What the result supports

- **Tier A** for `mr.ash` with every option, including `update.order = "random"` from a fresh
  process, and for `mr.ash.rss` except with 320 or more components and the ELBO.
- **The build flags matter.** The bits hold for the installed `-O2` build. The FMA control
  shows that a contracting compiler changes them, which matters for any native arm64 profile.

## Limits

- Rosetta, not native x86_64.
- One compiler, and one Armadillo and libstdc++ version.
- The thread dependence is measured at 1, 2, 3, 4 and 8 threads, on 4 processors.
