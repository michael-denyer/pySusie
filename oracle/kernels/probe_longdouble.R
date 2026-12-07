# Which reductions accumulate in long double on this R build.
#
#   oracle/run.sh oracle/kernels/probe_longdouble.R
#
# Each routine reduces 1, then 500 copies of 1e-16, then -1, at every other position with zeros
# between, so a routine with two interleaved accumulators keeps all of them in one. A sequential
# binary64 accumulator rounds every 1e-16 away against the 1 and ends at 0. An 80-bit
# accumulator keeps them and ends near 5e-14 (a mean near 5e-14 / n).
suppressPackageStartupMessages({ library(matrixStats); library(Rfast) })
v <- as.vector(rbind(c(1, rep(1e-16, 500), -1), 0))
n <- length(v)
X <- matrix(v, ncol = 1)
Xt <- t(X)
probes <- list(
  "base::sum" = sum(v), "base::mean" = mean(v) * n, "base::cumsum (last)" = cumsum(v)[n],
  "base::colSums" = colSums(X), "base::colMeans" = colMeans(X) * n,
  "base::rowSums" = rowSums(Xt), "base::rowMeans" = rowMeans(Xt) * n,
  "matrixStats::sum2" = sum2(v), "matrixStats::mean2" = mean2(v) * n,
  "matrixStats::colSums2" = colSums2(X), "matrixStats::colMeans2" = colMeans2(X) * n,
  "matrixStats::rowSums2" = rowSums2(Xt), "matrixStats::rowMeans2" = rowMeans2(Xt) * n,
  "matrixStats::colCumsums (last)" = colCumsums(X)[n],
  "Rfast::colsums" = Rfast::colsums(X), "Rfast::colmeans" = Rfast::colmeans(X) * n,
  "Rfast::rowsums" = Rfast::rowsums(Xt), "Rfast::rowmeans" = Rfast::rowmeans(Xt) * n
)
classify <- function(r) {
  if (r == 0) "binary64" else if (abs(r - 5e-14) < 1e-15) "80-bit" else sprintf("other (%.17g)", r)
}
for (name in names(probes)) cat(sprintf("%-34s %-24.17g %s\n", name, probes[[name]], classify(probes[[name]])))
cat(R.version.string, "|", R.version$platform, "| long double bytes", .Machine$sizeof.longdouble,
    "| matrixStats", as.character(packageVersion("matrixStats")), "| Rfast", as.character(packageVersion("Rfast")), "\n")
