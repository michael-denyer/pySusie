# What susieR's susie_post_outcome_configuration() does on the inputs the port refuses, which no
# locked case can hold because the port does not reproduce them. Run with
#   oracle/run.sh oracle/probes/outcome-refusals.R
# It writes one line per call to out/outcome-refusals.txt.
suppressPackageStartupMessages(library(susieR))
set.seed(3)
X <- matrix(rnorm(300 * 50), 300, 50)
y1 <- 0.4 * X[, 5] + rnorm(300)
y2 <- 0.4 * X[, 5] + rnorm(300)
f1 <- susie(X, y1, L = 5)
f2 <- susie(X, y2, L = 5)
l1 <- as.integer(sub("L", "", names(f1$sets$cs)[1]))
nan_lbf <- f2
nan_lbf$lbf_variable[as.integer(sub("L", "", names(f2$sets$cs)[1])), ] <- NaN
nan_alpha <- f2
nan_alpha$alpha[as.integer(sub("L", "", names(f2$sets$cs)[1])), 3] <- NaN
inf_lbf <- f2
inf_lbf$lbf_variable[as.integer(sub("L", "", names(f2$sets$cs)[1])), 7] <- Inf
calls <- list(
  "susiex, two traits named x" = quote(susie_post_outcome_configuration(list(x = f1, x = f2))),
  "coloc, two traits named x" = quote(susie_post_outcome_configuration(list(x = f1, x = f2), method = "coloc_pairwise")),
  "susiex, NaN lbf row of a set" = quote(susie_post_outcome_configuration(list(f1, nan_lbf))),
  "coloc, NaN lbf row of a set" = quote(susie_post_outcome_configuration(list(f1, nan_lbf), method = "coloc_pairwise")),
  "susiex, NaN in an alpha row of a set" = quote(susie_post_outcome_configuration(list(f1, nan_alpha))),
  "coloc, Inf in an lbf row of a set" = quote(susie_post_outcome_configuration(list(f1, inf_lbf), method = "coloc_pairwise"))
)
describe <- function(v) {
  if (is.null(v)) return("NULL")
  if (!is.null(v$coloc_pairwise)) {
    pp <- as.matrix(v$coloc_pairwise[, paste0("PP.H", 0:4)])
    return(sprintf("coloc table of %d rows, %d holding NaN", nrow(pp), sum(apply(is.nan(pp), 1, any))))
  }
  probs <- unlist(lapply(v$susiex, function(t) attr(t, "raw")$config_prob))
  sprintf("susiex of %d tuples, %d probabilities NaN", length(v$susiex), sum(is.nan(probs)))
}
lines <- vapply(names(calls), function(label) {
  warned <- character()
  res <- withCallingHandlers(
    tryCatch(describe(eval(calls[[label]])), error = function(e) paste("error:", conditionMessage(e))),
    warning = function(w) { warned <<- c(warned, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) invokeRestart("muffleMessage"))
  paste0(label, ": ", res, if (length(warned)) paste0("; warnings: ", paste(unique(warned), collapse = " | ")) else "")
}, "")
dir.create("out", showWarnings = FALSE)
writeLines(lines, "out/outcome-refusals.txt")
