# The oracle's time for `XtX %*% v` at p = 5000, the baseline for `cargo bench --bench matvec`.
#
#   oracle/run.sh oracle/kernels/bench_matvec.R
#
# R's time includes its NaN scan over the whole matrix and the result allocation.
p <- 5000
set.seed(1)
XtX <- matrix(runif(p * p) - 0.5, p)
v <- runif(p) - 0.5
ms <- replicate(7, system.time(for (i in 1:50) XtX %*% v)[["elapsed"]] / 50 * 1e3)
cat(sprintf("R %s, BLAS %s: XtX %%*%% v at p = %d, per call min %.2f ms, median %.2f ms (7 rounds of 50)\n",
            paste(R.version$major, R.version$minor, sep = "."), extSoftVersion()[["BLAS"]], p,
            min(ms), stats::median(ms)))
