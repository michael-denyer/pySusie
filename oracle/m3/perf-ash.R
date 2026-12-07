# One round of PR9l's perf probe on the oracle side, the call of the ash probe in
# oracle/probes/pr9-baselines.R: susie(X[, 1:300], y, L = 10, unmappable_effects = "ash",
# max_iter = 30) on unmappable_data. The round times one fit after one untimed fit, which lets
# the byte compiler run, and prints the iteration count and final objective, so the caller can
# check both sides did the same work, and the process's peak resident memory after the fits.
#
#   Rscript oracle/m3/perf-ash.R susie               one round
#   Rscript oracle/m3/perf-ash.R dump <dump-dir>      write X and y
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(unmappable_data, package = "susieR")
X <- unmappable_data$X[, 1:300]
y <- unmappable_data$y

wb <- function(x, dir, name) writeBin(as.vector(x), file.path(dir, name), size = 8L, endian = "little")
if (args[1] == "dump") {
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  wb(X, args[2], "X.f64")
  wb(y, args[2], "y.f64")
  writeLines(format(c(nrow(X), ncol(X)), scientific = FALSE), file.path(args[2], "dims.txt"))
  quit(save = "no")
}

fit_once <- function() {
  suppressWarnings(suppressMessages(susie(X, y, L = 10, unmappable_effects = "ash", max_iter = 30)))
}
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
