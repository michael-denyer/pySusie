# Whether a NaN ELBO under R_mismatch gives susieR a convergence_reason the port does not. A
# slot_prior_betabinom with a_beta = b_beta = 1e308 makes the slot term of the ELBO NaN, because
# lbeta(1e308 + k, 1e308 + L - k) and lbeta(1e308, 1e308) are both -Inf. Each line is one fit of
# a region of rss_mismatch_cases with L = 2: the region, R_mismatch, whether the slot prior is
# on, the convergence_method passed, max_iter, then converged and convergence_reason.
#
#   oracle/run.sh oracle/probes/lambda-infl-nan-elbo.R
#
# It writes out/lambda-infl-nan-elbo/r.txt, and each region's z, R and B as little-endian
# doubles that oracle/probes/lambda-infl-nan-elbo.py reads to run the same fits on the port.
suppressPackageStartupMessages(library(susieR))
data(rss_mismatch_cases, package = "susieR")
dir <- "out/lambda-infl-nan-elbo"
dir.create(dir, recursive = TRUE, showWarnings = FALSE)
lines <- character()
for (region in c("ser_fallback", "multi_panel")) {
  d <- rss_mismatch_cases[[region]]
  panels <- if (is.list(d$R)) d$R else list(d$R)
  writeBin(as.double(d$z), file.path(dir, paste0(region, "-z.bin")))
  for (i in seq_along(panels)) {
    writeBin(as.double(panels[[i]]), file.path(dir, sprintf("%s-R%d.bin", region, i)))
  }
  writeLines(c(format(d$n, digits = 17), paste(format(d$B, digits = 17), collapse = ","),
               length(panels)), file.path(dir, paste0(region, "-meta.txt")))
  for (mode in c("eb", "eb_mix")) for (slot in c(FALSE, TRUE)) for (method in c("elbo", "pip")) {
    for (k in 1:8) {
      args <- list(z = d$z, R = d$R, n = d$n, R_finite = d$B, R_mismatch = mode, L = 2,
                   max_iter = k, convergence_method = method)
      if (slot) args$slot_prior <- slot_prior_betabinom(a_beta = 1e308, b_beta = 1e308)
      fit <- suppressWarnings(suppressMessages(
        tryCatch(do.call(susie_rss, args), error = function(e) conditionMessage(e))))
      tag <- paste(region, mode, slot, method, k)
      lines <- c(lines, if (is.character(fit)) {
        paste(tag, "ERROR", fit)
      } else {
        paste(tag, fit$converged,
              if (is.null(fit$convergence_reason)) "NULL" else fit$convergence_reason)
      })
    }
  }
}
writeLines(lines, file.path(dir, "r.txt"))
