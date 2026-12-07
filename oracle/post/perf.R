# PR5's perf probe: wall time of susie_get_cs(fit, X = X) on unmappable_data, seven rounds.
# Writes out/post-perf/unmappable/, whose inputs feed the Rust side of the probe
# (`post_perf_get_cs` in crates/susie-core/tests/post.rs) and whose output holds the oracle's
# elapsed seconds and the sets, so the Rust run can also check its result.
#
#   oracle/run.sh oracle/post/perf.R
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))

data(unmappable_data, package = "susieR")
X <- unname(unmappable_data$X)
attributes(X) <- list(dim = dim(X))
y <- unmappable_data$y
set.seed(1)
fit <- susie(X, y, L = 10)
rounds <- 7
elapsed <- numeric(rounds)
sets <- NULL
for (r in seq_len(rounds)) {
  set.seed(1)
  elapsed[r] <- system.time(sets <- susie_get_cs(fit, X = X))[["elapsed"]]
}
cat("susie_get_cs elapsed (s):", sprintf("%.4f", elapsed), " median", sprintf("%.4f", median(elapsed)), "\n")
write_golden_case(file.path("out", "post-perf", "unmappable"), "unmappable",
                  "set.seed(1); susie_get_cs(susie(X, y, L = 10), X = X), timed",
                  list(alpha = fit$alpha, V = fit$V, null_index = fit$null_index, X = X),
                  list(sets = sets, elapsed = elapsed), seed = 1L)
