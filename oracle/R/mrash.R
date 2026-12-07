# Helpers for the mr.ash cases of PR9k. Source oracle/R/cases.R first.
#
# Armadillo's random generator lives for the whole R process and set.seed() never reaches it.
# A call that draws from it therefore runs in a fresh R process, where the stream starts over,
# so a case's output does not depend on which cases ran before it.

# Calls the R function named by `fn` (R source, such as "susieR:::random_order") on `args` in a
# fresh R process and returns its value. Warnings raised there are raised again here, in order.
# `fn` is evaluated as R source by design: it comes from the helpers below, never from outside
# the repository.
in_fresh_r <- function(fn, args) {
  input <- tempfile(fileext = ".rds")
  output <- tempfile(fileext = ".rds")
  on.exit(unlink(c(input, output)))
  saveRDS(list(fn = fn, args = args), input)
  code <- paste(
    "a <- commandArgs(TRUE)",
    "suppressPackageStartupMessages(library(susieR))",
    "job <- readRDS(a[1])",
    "warned <- character()",
    "value <- withCallingHandlers(",
    "  tryCatch(do.call(eval(parse(text = job$fn)), job$args), error = function(e) e),",
    "  warning = function(w) { warned <<- c(warned, conditionMessage(w)); invokeRestart('muffleWarning') })",
    "saveRDS(list(value = value, warned = warned), a[2])",
    sep = "\n")
  status <- run_fresh_r(code, c(input, output))
  if (status != 0) stop("the fresh R process exited with status ", status)
  result <- readRDS(output)
  for (text in result$warned) warning(text, call. = FALSE)
  if (inherits(result$value, "error")) stop(conditionMessage(result$value), call. = FALSE)
  result$value
}

# Runs the R source `code` in a fresh R process, with `args` as its commandArgs(TRUE), and returns
# the process's exit status. Under oracle/macos/rref.sh, which names itself in SUSIE_RSCRIPT, the
# child starts through rref.sh too: Rscript would start bin/R through /bin/sh, macOS would drop
# DYLD_LIBRARY_PATH there, and the child would load the vecLib BLAS that lib/libRblas.dylib names.
run_fresh_r <- function(code, args) {
  rscript <- Sys.getenv("SUSIE_RSCRIPT")
  if (nzchar(rscript)) return(system2(rscript, c("-e", shQuote(code), "--args", args)))
  system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", "-e", shQuote(code), args))
}

# susieR:::random_order(p, numiter) in a fresh R process, after `burn` earlier calls there:
# `burn` is a list of c(p, numiter) pairs, each one a call whose result is thrown away.
random_order_fresh <- function(p, numiter, burn = list()) {
  in_fresh_r("function(p, numiter, burn) {
    for (b in burn) susieR:::random_order(as.integer(b[1]), as.integer(b[2]))
    susieR:::random_order(p, numiter)
  }", list(p = as.integer(p), numiter = as.integer(numiter), burn = burn))
}

# mr.ash(...) in a fresh R process, for update.order = "random". `arma_burn` is as `burn` above.
mr_ash_fresh <- function(..., arma_burn = list()) {
  in_fresh_r("function(args, burn) {
    for (b in burn) susieR:::random_order(as.integer(b[1]), as.integer(b[2]))
    do.call(mr.ash, args)
  }", list(args = list(...), burn = arma_burn))
}

# The getters of a mr.ash fit, each on the fit of its other arguments.
mr_ash_coef_case <- function(...) coef(mr.ash(...))
mr_ash_predict_case <- function(..., newx, type = "response") {
  fit <- mr.ash(...)
  if (missing(newx)) predict(fit, type = type) else predict(fit, newx, type = type)
}
mr_ash_full_posterior_case <- function(...) get.full.posterior(mr.ash(...))
