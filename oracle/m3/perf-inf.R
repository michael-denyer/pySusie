# One round of PR9i's perf probe on the oracle side, the calls of the inf_ind and inf_ss probes
# in oracle/probes/pr9-baselines.R on N3finemapping: susie(X, y, L = 10, unmappable_effects =
# "inf") and susie_ss(XtX, Xty, yty, n, L = 10, unmappable_effects = "inf") with the sufficient
# statistics of compute_suff_stat(X, y). The round times one fit after one untimed fit, which lets
# the byte compiler run, and prints the iteration count and final objective, so the caller can
# check both sides did the same work, and the process's peak resident memory after the fits.
#
#   Rscript oracle/m3/perf-inf.R susie|susie_ss      one round of that call
#   Rscript oracle/m3/perf-inf.R dump <dump-dir>      write X, y, XtX, Xty, yty and n
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(N3finemapping, package = "susieR")
X <- N3finemapping$X
y <- N3finemapping$Y[, 1]

wb <- function(x, dir, name) writeBin(as.vector(x), file.path(dir, name), size = 8L, endian = "little")
if (args[1] == "dump") {
  ss <- compute_suff_stat(X, y)
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  wb(X, args[2], "X.f64")
  wb(y, args[2], "y.f64")
  wb(ss$XtX, args[2], "XtX.f64")
  wb(ss$Xty, args[2], "Xty.f64")
  writeLines(format(c(nrow(X), ncol(X)), scientific = FALSE), file.path(args[2], "dims.txt"))
  writeLines(sprintf("%.17g", c(ss$yty, ss$n)), file.path(args[2], "scalars.txt"))
  quit(save = "no")
}

fit_once <- if (args[1] == "susie") {
  function() suppressWarnings(suppressMessages(susie(X, y, L = 10, unmappable_effects = "inf")))
} else {
  ss <- compute_suff_stat(X, y)
  function() suppressWarnings(suppressMessages(
    susie_ss(ss$XtX, ss$Xty, ss$yty, ss$n, L = 10, unmappable_effects = "inf")))
}
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
