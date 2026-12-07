# Times R's chol() on the potrf gate's positive definite inputs above order 64, for comparison
# with the port's rmath::lapack::chol (the Rust test chol_timing_above_order_64).
#
#   Rscript oracle/probes/potrf-gate/time-chol.R <dump-dir>
#
# Each order runs seven rounds of enough calls to take about 0.2 s, and prints the median
# seconds per call.
args <- commandArgs(trailingOnly = TRUE)
for (id in c("pd_129", "pd_513", "pd_1025")) {
  n <- as.integer(sub(".*_", "", id))
  a <- matrix(readBin(file.path(args[1], "m", "chol", paste0(id, ".A.f64")), "double", n * n,
                      size = 8L, endian = "little"), n, n)
  invisible(chol(a))
  calls <- max(1L, as.integer(0.2 / max(system.time(chol(a))[["elapsed"]], 1e-4)))
  per_call <- vapply(1:7, function(i) {
    system.time(for (k in seq_len(calls)) chol(a))[["elapsed"]] / calls
  }, numeric(1))
  cat(sprintf("R chol order %d: median %.3e s per call over 7 rounds of %d calls\n", n,
              median(per_call), calls))
}
