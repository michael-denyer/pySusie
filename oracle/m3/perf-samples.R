# One round of PR9b's perf probe on the oracle side: susie_get_posterior_samples(fit, 1000) after
# set.seed(1), on a fit of N3finemapping with L = 10, timed after one untimed call. Prints the
# wall time, two exact summaries of the draws (so the caller can check both sides drew the same)
# and the process's peak resident memory.
#
#   Rscript oracle/m3/perf-samples.R              one round
#   Rscript oracle/m3/perf-samples.R <dump-dir>   write X and y for the Python side instead
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(N3finemapping, package = "susieR")
X <- N3finemapping$X
y <- N3finemapping$Y[, 1]

if (length(args) > 0) {
  dir.create(args[1], recursive = TRUE, showWarnings = FALSE)
  con <- file(file.path(args[1], "X.f64"), "wb")
  for (j in seq_len(ncol(X))) writeBin(X[, j], con, size = 8L, endian = "little")
  close(con)
  writeBin(as.vector(y), file.path(args[1], "y.f64"), size = 8L, endian = "little")
  writeLines(as.character(nrow(X)), file.path(args[1], "n.txt"))
  quit(save = "no")
}

fit <- suppressWarnings(suppressMessages(susie(X, y, L = 10)))
draw <- function() {
  set.seed(1)
  susie_get_posterior_samples(fit, 1000)
}
invisible(draw())
elapsed <- system.time(samples <- draw())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_nonzero %d\n", sum(samples$b != 0)))
cat(sprintf("oracle_largest %.17g\n", max(abs(samples$b))))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
