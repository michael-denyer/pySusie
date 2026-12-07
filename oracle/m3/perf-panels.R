# One round of PR9j's perf probe on the oracle side: the rss_mismatch vignette's multi-panel call
# susie_rss(z = mp$z, R = mp$R, n = mp$n), the call of the multi_panel probe in
# oracle/probes/pr9-baselines.R. The round times one fit after one untimed fit, which lets the
# byte compiler run, and prints the iteration count, the final objective and the panel weights,
# so the caller can check both sides did the same work, and the process's peak resident memory
# after the fits.
#
#   Rscript oracle/m3/perf-panels.R fit                one round
#   Rscript oracle/m3/perf-panels.R dump <dump-dir>    write z, the two panels and n
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data("rss_mismatch_cases", package = "susieR", envir = environment())
mp <- rss_mismatch_cases$multi_panel

wb <- function(x, dir, name) writeBin(as.vector(x), file.path(dir, name), size = 8L, endian = "little")
if (args[1] == "dump") {
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  wb(mp$z, args[2], "z.f64")
  for (k in seq_along(mp$R)) wb(mp$R[[k]], args[2], sprintf("R%d.f64", k))
  writeLines(format(c(length(mp$z), length(mp$R)), scientific = FALSE), file.path(args[2], "dims.txt"))
  writeLines(sprintf("%.17g", mp$n), file.path(args[2], "n.txt"))
  quit(save = "no")
}

fit_once <- function() suppressWarnings(suppressMessages(susie_rss(z = mp$z, R = mp$R, n = mp$n)))
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_omega %.17g\n", fit$omega_weights[1]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
