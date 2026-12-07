# One round of PR9e's perf probe on the oracle side: susie_rss(z, R, n, R_finite = B,
# R_mismatch = "eb_mix", track_fit = TRUE, control = susie_rss_control(mixture_reference_p = 1e-6))
# on the ld_mismatch region of rss_mismatch_cases. The fit takes tens of milliseconds, so the
# round times 20 fits after one untimed fit, which lets the byte compiler run, and prints their
# mean. Also prints the iteration count and final objective (so the caller can check both sides
# did the same work) and the process's peak resident memory.
#
#   Rscript oracle/m3/perf-mismatch.R              one round
#   Rscript oracle/m3/perf-mismatch.R <dump-dir>   write z, R, n and B for the Python side
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(rss_mismatch_cases, package = "susieR")
d <- rss_mismatch_cases$ld_mismatch

if (length(args) > 0) {
  dir.create(args[1], recursive = TRUE, showWarnings = FALSE)
  writeBin(as.vector(d$z), file.path(args[1], "z.f64"), size = 8L, endian = "little")
  writeBin(as.vector(d$R), file.path(args[1], "R.f64"), size = 8L, endian = "little")
  writeLines(format(c(d$n, d$B), digits = 17), file.path(args[1], "n-B.txt"))
  quit(save = "no")
}

fit_once <- function() {
  suppressWarnings(suppressMessages(susie_rss(
    z = d$z, R = d$R, n = d$n, R_finite = d$B, R_mismatch = "eb_mix", track_fit = TRUE,
    control = susie_rss_control(mixture_reference_p = 1e-6))))
}
fits <- 20
invisible(fit_once())
elapsed <- system.time(for (i in seq_len(fits)) fit <- fit_once())[["elapsed"]] / fits
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.5f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
