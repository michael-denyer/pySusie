# Shows what susieR does with the susie_rss() calls under R_finite or R_mismatch that the port
# still refuses, or cannot express, so no corpus case locks them: the NIG method with a null
# weight, the NIG method with a variance grid, and a mixture_reference_p that is not one number.
# Each line gives the call and either susieR's error or a summary of the fit.
# Run: oracle/run.sh oracle/probes/rss-refusals.R   (writes out/rss-refusals.txt)

suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")
source("oracle/R/cases.R")
out <- file("/work/out/rss-refusals.txt", "w")
say <- function(...) { line <- paste0(...); writeLines(line, out); message(line) }

blocks <- build_dataset(list(name = "sim_ld", sim_seed = 21, n = 200, p = 60, ld = "block",
                             rho = 0.97, block_size = 6, k = 3))
z <- blocks$z
R <- blocks$R
n <- blocks$n

probe <- function(label, ...) {
  warned <- character()
  fit <- withCallingHandlers(
    tryCatch(suppressMessages(susie_rss(z = z, R = R, n = n, L = 5, ...)),
             error = function(e) conditionMessage(e)),
    warning = function(w) {
      warned <<- c(warned, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  result <- if (is.character(fit)) {
    paste0("error: ", fit)
  } else {
    paste0("fit: niter ", fit$niter, ", converged ", fit$converged,
           ", sigma2 ", format(fit$sigma2, digits = 17),
           ", rv ", paste(format(fit$rv, digits = 6), collapse = " "),
           ", V ", paste(format(fit$V, digits = 6), collapse = " "),
           ", any NaN in alpha ", anyNA(fit$alpha), ", any NaN in pip ", anyNA(fit$pip))
  }
  say(label, " => ", result)
  if (length(warned)) say("  warnings: ", paste(unique(warned), collapse = " | "))
}

nig <- "NIG"
probe("NIG, R_finite = 400, null_weight = 0.2", R_finite = 400, estimate_residual_method = nig,
      null_weight = 0.2)
probe("NIG, R_finite = 400, R_mismatch = eb, null_weight = 0.2", R_finite = 400, R_mismatch = "eb",
      estimate_residual_method = nig, null_weight = 0.2)
probe("NIG, R_mismatch = eb_mix, null_weight = 0.2", R_mismatch = "eb_mix",
      estimate_residual_method = nig, null_weight = 0.2)
probe("NIG, R_finite = 400, R_mismatch = eb, grid", R_finite = 400, R_mismatch = "eb",
      estimate_residual_method = nig, prior_variance_grid = c(1, 10, 50))
probe("NIG, R_finite = 400, grid", R_finite = 400, estimate_residual_method = nig,
      prior_variance_grid = c(1, 10, 50))
probe("NIG, R_finite = 400, R_mismatch = eb, grid, max_iter = 1", R_finite = 400,
      R_mismatch = "eb", estimate_residual_method = nig, prior_variance_grid = c(1, 10, 50),
      max_iter = 1)
probe("mixture_reference_p = \"a\"", R_mismatch = "eb_mix",
      control = list(mixture_reference_p = "a"))
probe("mixture_reference_p = c(0.1, 0.2)", R_mismatch = "eb_mix",
      control = list(mixture_reference_p = c(0.1, 0.2)))
close(out)
