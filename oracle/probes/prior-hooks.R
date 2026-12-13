# The fits that python/tests/test_ibss_exports.py pins for prior hooks registered as S3 methods
# on the data's class. "fixed": every pre hook returns V = 0.5 and every post hook V = 1.5, with
# the model unchanged. "rebase-pre" and "rebase-post": during effect 2's update the pre or the
# post hook negates mu[1, ]. susieR keeps the fitted values without effect l in
# model$fitted_without_l, so that hook also rebases them on the edited effect 1; the port rebases
# them itself. One line per field, each value as a hex double, matrices in column-major order.
# results/prior-hooks.txt holds the standard output of both runs.
#   oracle/macos/rref.sh -f oracle/probes/prior-hooks.R     (macOS arm64)
#   oracle/run.sh oracle/probes/prior-hooks.R               (x86_64 Linux)
suppressPackageStartupMessages(library(susieR))
cat(R.version$platform, "susieR", as.character(packageVersion("susieR")), "\n")
X <- cbind(c(1, -1, 0, 2, -2, 1), c(0, 1, 1, -1, 0, -1))
y <- c(2, -1, 1, 3, -3, 0)

workhorse <- function(hooked, ...) {
  init <- susie(X, y, L = 2, residual_variance = 2, estimate_residual_variance = FALSE,
                estimate_prior_method = "EM", coverage = 0, ..., init_only = TRUE)
  # After the data's own classes, so that only the hook generics reach these methods.
  class(init$data) <- c(class(init$data), hooked)
  suppressWarnings(susie_workhorse(init$data, init$params))
}
show <- function(label, values) {
  cat(label, paste(sprintf("%a", values), collapse = " "), "\n")
}
hook <- function(phase, hooked, method) {
  registerS3method(paste0(phase, "_loglik_prior_hook"), hooked, method,
                   envir = asNamespace("susieR"))
}

hook("pre", "fixed", function(data, params, model, ser_stats, l, V_init) {
  list(V = 0.5, model = model)
})
hook("post", "fixed", function(data, params, model, ser_stats, l, V_init) {
  list(V = 1.5, model = model)
})
fit <- workhorse("fixed", max_iter = 2)
for (name in c("alpha", "mu", "mu2", "KL", "elbo", "V")) {
  show(paste0("fixed-", name), fit[[name]])
}

negate_first <- function(data, params, model, ser_stats, l, V_init) {
  if (l != 2) {
    return(NextMethod())
  }
  model$mu[1, ] <- -model$mu[1, ]
  model$fitted_without_l <- susieR:::compute_Xb(data$X, model$alpha[1, ] * model$mu[1, ])
  list(V = V_init, model = model)
}
for (phase in c("pre", "post")) {
  hooked <- paste0("rebase_", phase)
  hook(phase, hooked, negate_first)
  fit <- workhorse(hooked, max_iter = 1, estimate_prior_variance = FALSE,
                   intercept = FALSE, standardize = FALSE)
  show(paste0("rebase-", phase), fit$fitted)
}
