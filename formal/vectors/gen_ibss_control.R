# Writes out/ibss_control.json: IBSS outer-loop control vectors for formal/tla/IBSSLoop.tla and
# for tests of the Rust port's fit::ibss and fit::converge, none of which reads it yet. Run
# through formal/vectors/regen.sh.
#
# Each case runs susieR's real susie_workhorse() loop and its finalization, which gives the
# PIP and the trimmed V (R/susie_workhorse.R:64-129), its real
# check_convergence.default() (R/model_methods.R:196-300) and check_alpha_pip_cycle_convergence()
# (R/susie_utils.R:298-363), and susie_get_pip() (R/susie_get_functions.R:634-682). Only the
# arithmetic is scripted: ibss_fit() returns the case's alpha (and, when given, prior variances V)
# for that iteration, get_objective() returns the case's ELBO, update_model_variance() adds 1 to
# sigma2, and ibss_initialize(), trim_null_effects() and ibss_finalize() are reduced to what the
# loop reads and returns.
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))
options(warn = 0)

ns <- asNamespace("susieR")

f64_bits <- function(x) {
  if (length(x) == 0L) return(I(character(0)))
  r <- writeBin(as.double(x), raw(), size = 8L, endian = "big")
  I(apply(matrix(as.character(r), nrow = 8L), 2L, paste, collapse = ""))
}
f64_1 <- function(x) { stopifnot(length(x) == 1L); as.character(unclass(f64_bits(x))) }
f64_rows <- function(m) lapply(seq_len(nrow(m)), function(i) f64_bits(m[i, ]))
null_or <- function(x, f = identity) if (is.null(x)) NULL else f(x)

# --- Token bookkeeping: every alpha matrix the loop can hold gets a name -----------------------

token_add <- function(st, name, m) {
  st$token_names <- c(st$token_names, name)
  st$token_mats[[name]] <- m
}
# All token names whose matrix is bit-identical to m. History entries are matrices, so two
# iterations that produced identical alphas cannot be told apart and both names are accepted.
token_set <- function(st, m) {
  hits <- st$token_names[vapply(st$token_mats[st$token_names], identical, logical(1), m)]
  if (length(hits) == 0L) stop("alpha matrix matches no known token")
  I(hits)
}
log_event <- function(st, ev) st$events[[length(st$events) + 1L]] <- ev

# --- Scripted pieces --------------------------------------------------------------------------

ibss_initialize.scripted <- function(data, params) {
  p <- ncol(data$alpha0)
  structure(list(alpha = data$alpha0, V = data$V, sigma2 = 1, null_index = data$null_index,
                 pi = rep(1 / p, p), converged = FALSE), class = "susie")
}
get_objective.scripted <- function(data, params, model) {
  st <- data$state
  log_event(st, list(event = "objective", iter = st$iter))
  data$elbo[st$iter]
}
update_model_variance.scripted <- function(data, params, model) {
  st <- data$state
  log_event(st, list(event = "variance", iter = st$iter))
  model$sigma2 <- model$sigma2 + 1
  model
}
trim_null_effects.scripted <- function(data, params, model) model
# The state diffs check_alpha_pip_cycle_convergence would compare at this check, one per history
# entry, newest first (lag 1, 2, ...): R/susie_utils.R:305-327 and 330-340, the same expressions
# on the same stored alpha and PIP histories. Recorded at every check, PIP path or not, so a model
# that takes the PIP path where R did not still reads R's arithmetic.
lag_diffs <- function(model, params) {
  prior_tol <- if (!is.null(params$prior_tol)) params$prior_tol else 1e-9
  alpha_pip <- function(alpha) { tmp <- model; tmp$alpha <- alpha
                                 susie_get_pip(tmp, prior_tol = prior_tol) }
  current_alpha <- model$alpha
  current_pip <- alpha_pip(current_alpha)
  ah <- model$runtime$alpha_history
  ph <- model$runtime$pip_history
  if (is.null(ah) || is.null(ph)) {
    ah <- list(model$runtime$prev_alpha)
    ph <- list(alpha_pip(model$runtime$prev_alpha))
  }
  n <- length(ah)
  vapply(seq_len(n), function(k) max(max(abs(current_alpha - ah[[n - k + 1]])),
                                     max(abs(current_pip - ph[[n - k + 1]]))), numeric(1))
}
check_convergence.scripted <- function(data, params, model, elbo, iter) {
  st <- data$state
  st$elbo_diff[iter] <- elbo[iter + 1] - model$runtime$prev_elbo
  st$lag_diff[[iter]] <- if (iter > 1) lag_diffs(model, params) else numeric(0)
  m <- ns$check_convergence.default(data, params, model, elbo, iter)
  if (!identical(m$alpha, data$alpha[[iter]])) token_add(st, paste0("avg@", iter), m$alpha)
  hist <- m$runtime$alpha_history
  log_event(st, list(event = "check", iter = iter, converged = m$converged,
                     reason = m$convergence_reason,
                     history = lapply(hist, function(h) token_set(st, h))))
  m
}
scripted_ibss_fit <- function(data, params, model) {
  st <- data$state
  st$iter <- st$iter + 1L
  i <- st$iter
  if (i > length(data$alpha)) stop("script exhausted at iteration ", i)
  log_event(st, list(event = "fit", iter = i, sigma2_seen = model$sigma2,
                     alpha_in = token_set(st, model$alpha)))
  model$alpha <- data$alpha[[i]]
  if (!is.null(data$Vs)) model$V <- data$Vs[[i]]
  if (!is.null(data$lambda)) model$runtime$lambda_bias_diff <- data$lambda[i]
  model
}
scripted_ibss_finalize <- function(data, params, model, elbo = NULL, iter = NA_integer_,
                                   tracking = NULL) {
  model$niter <- iter
  model
}

for (g in c("ibss_initialize", "get_objective", "update_model_variance", "trim_null_effects",
            "check_convergence")) {
  registerS3method(g, "scripted", get(paste0(g, ".scripted")), envir = ns)
}
utils::assignInNamespace("ibss_fit", scripted_ibss_fit, ns = "susieR")
utils::assignInNamespace("ibss_finalize", scripted_ibss_finalize, ns = "susieR")

# --- One case ---------------------------------------------------------------------------------

run_case <- function(id, tags, description, method, max_iter, elbo, alpha,
                     tol = 1e-3, alpha0 = matrix(1 / 3, 2L, 3L), V = c(1, 1), null_index = 0L,
                     lambda = NULL, window = NULL, prior_tol = 1e-9, Vs = NULL) {
  stopifnot(length(elbo) == length(alpha), is.null(lambda) || length(lambda) == length(alpha),
            is.null(Vs) || length(Vs) == length(alpha))
  st <- new.env()
  st$iter <- 0L
  st$events <- list()
  st$elbo_diff <- rep(NA_real_, length(alpha))
  st$lag_diff <- list()
  st$token_names <- character(0)
  st$token_mats <- list()
  token_add(st, "a0", alpha0)
  for (i in seq_along(alpha)) token_add(st, paste0("a", i), alpha[[i]])
  data <- structure(list(alpha0 = alpha0, alpha = alpha, elbo = elbo, lambda = lambda, V = V,
                         Vs = Vs, null_index = null_index, state = st), class = "scripted")
  params <- list(max_iter = max_iter, tol = tol, convergence_method = method, verbose = FALSE,
                 track_fit = FALSE, pip_stall_window = window, prior_tol = prior_tol,
                 L_greedy = NULL, unmappable_effects = NULL, use_NIG = FALSE, refine = FALSE)
  res <- tryCatch(golden_capture(ns$susie_workhorse(data, params)),
                  error = function(e) stop("case ", id, ": ", conditionMessage(e), call. = FALSE))
  fit <- res$value
  niter <- fit$niter

  names_ <- st$token_names

  list(
    id = id, tags = I(tags), description = description,
    params = list(convergence_method = method, tol = f64_1(tol), max_iter = as.integer(max_iter),
                  pip_stall_window = null_or(window, as.integer), prior_tol = f64_1(prior_tol)),
    model = list(L = nrow(alpha0), p = ncol(alpha0), V = f64_bits(V),
                 null_index = as.integer(null_index), alpha0 = f64_rows(alpha0)),
    script = lapply(seq_along(alpha), function(i) list(
      iter = i, elbo = f64_1(elbo[i]), alpha = f64_rows(alpha[[i]]),
      V = null_or(Vs[[i]], f64_bits), lambda_bias_diff = null_or(lambda[i], f64_1))),
    expected = list(
      niter = as.integer(niter), converged = fit$converged,
      convergence_reason = fit$convergence_reason,
      sigma2 = f64_1(fit$sigma2), alpha = f64_rows(fit$alpha), elbo = f64_bits(fit$elbo),
      messages = res$messages, events = st$events),
    derived = list(
      elbo_diff = f64_bits(st$elbo_diff[seq_len(niter)]),
      tokens = lapply(setNames(names_, names_), function(n) f64_rows(st$token_mats[[n]])),
      lag_diff = lapply(seq_len(niter), function(i) f64_bits(st$lag_diff[[i]])))
  )
}

# --- Alpha matrices (L = 2 effects, p = 3 variables) ------------------------------------------

mk <- function(r1, r2) rbind(r1, r2, deparse.level = 0)
M <- list(
  mk(c(0.5, 0.25, 0.25), c(0.25, 0.5, 0.25)),
  mk(c(0.25, 0.5, 0.25), c(0.5, 0.25, 0.25)),
  mk(c(0.25, 0.25, 0.5), c(0.25, 0.25, 0.5)),
  mk(c(0.125, 0.75, 0.125), c(0.75, 0.125, 0.125)),
  mk(c(0.375, 0.375, 0.25), c(0.125, 0.125, 0.75)),
  mk(c(0.625, 0.125, 0.25), c(0.25, 0.625, 0.125)),
  mk(c(0.75, 0.125, 0.125), c(0.125, 0.75, 0.125)),
  mk(c(0.125, 0.125, 0.75), c(0.375, 0.375, 0.25))
)
far <- function(n) M[(seq_len(n) - 1L) %% length(M) + 1L]  # pairwise far apart
nudge <- function(m, d) { m[1, 1] <- m[1, 1] + d; m[1, 2] <- m[1, 2] - d; m }
t10 <- 2^-10  # a dyadic tolerance, so threshold diffs are exact

# Two effects that move the same column by delta: max |d alpha| = delta, max |d PIP| ~ 2 delta.
pd0 <- mk(c(0.5, 0.5, 0), c(0.5, 0.5, 0))
pd1 <- mk(c(0.5, 0.4994, 0.0006), c(0.5, 0.4994, 0.0006))

cases <- list(
  # ELBO rule: converged when 0 <= diff < tol (R/model_methods.R:280).
  run_case("elbo-converge-iter2", c("elbo"), "diff 5e-4 at iteration 2 converges",
           "elbo", 10, c(-10, -10 + 5e-4), far(2)),
  run_case("elbo-diff-equals-tol", c("elbo", "threshold"),
           "diff exactly tol (0 to 0.001) is not converged; diff 0 then converges",
           "elbo", 10, c(0, 1e-3, 1e-3), far(3)),
  run_case("elbo-diff-equals-minus-tol", c("elbo", "threshold"),
           "diff exactly -tol: no decrease message, not converged",
           "elbo", 10, c(0, -1e-3, -1e-3), far(3)),
  run_case("elbo-inexact-tol", c("elbo", "threshold"),
           "1 to 1.001 subtracts to 9.999999999998899e-4 < tol, so it converges at 2",
           "elbo", 10, c(1, 1.001), far(2)),
  run_case("elbo-decrease-message", c("elbo", "message"),
           "diff -0.5 < -tol emits the ELBO-decrease message and does not converge",
           "elbo", 10, c(0, -0.5, -0.5), far(3)),
  run_case("elbo-tiny-negative", c("elbo", "threshold"),
           "diff -1e-12 is inside (-tol, 0): no message and no convergence",
           "elbo", 10, c(5, 5 - 1e-12, 5 - 1e-12), far(3)),
  run_case("elbo-zero-diff", c("elbo"), "diff exactly 0 converges",
           "elbo", 10, c(5, 5), far(2)),
  run_case("elbo-never-converges", c("elbo", "max_iter"),
           "ELBO grows by 1 each iteration; max_iter 4 ends unconverged with the warning",
           "elbo", 4, c(1, 2, 3, 4), far(4)),
  run_case("elbo-max-iter-1", c("elbo", "max_iter"),
           "max_iter 1: iteration 1 is never checked, so the fit cannot converge",
           "elbo", 1, c(0), far(1)),
  run_case("elbo-converge-at-max-iter", c("elbo", "max_iter"),
           "converges at iteration 3 = max_iter, so no warning",
           "elbo", 3, c(0, 1, 1), far(3)),
  run_case("elbo-nan-iter1-pip-fixed-point", c("elbo", "nonfinite", "pip"),
           "NaN at iteration 1 is skipped, then poisons iteration 2, which falls back to PIP and finds a fixed point",
           "elbo", 10, c(NaN, 1), c(far(1), far(1))),
  run_case("elbo-nan-iter1-then-elbo", c("elbo", "nonfinite", "pip"),
           "NaN at iteration 1; PIP fallback at 2 does not converge; ELBO rule converges at 3",
           "elbo", 10, c(NaN, 1, 1 + 1e-4), far(3)),
  run_case("elbo-na-iter2", c("elbo", "nonfinite", "pip"),
           "NA_real_ at iteration 2 forces PIP fallback at 2 and 3; ELBO rule converges at 4",
           "elbo", 10, c(0, NA_real_, 1, 1), far(4)),
  run_case("elbo-inf-iter2", c("elbo", "nonfinite", "pip"),
           "+Inf at iteration 2: diff +Inf at 2 and -Inf at 3 both fall back to PIP",
           "elbo", 10, c(0, Inf, 1, 1), far(4)),
  run_case("elbo-minus-inf-iter1", c("elbo", "nonfinite", "pip"),
           "-Inf at iteration 1 makes the iteration-2 diff +Inf",
           "elbo", 10, c(-Inf, 0, 0), far(3)),
  run_case("elbo-stale-history", c("elbo", "nonfinite", "pip", "history"),
           paste("NaN at iterations 3 and 6. PIP history is appended only on PIP-path iterations,",
                 "so at 6 it holds a2, a3, a4 but not a5; a6 = a3 is a lag-2 cycle there"),
           "elbo", 10, c(0, 1, NaN, 5, 9, NaN),
           c(far(5), list(M[[3]]))),
  run_case("elbo-lambda-guard", c("elbo", "lambda"),
           "ELBO converges at 2 but lambda_bias_diff 0.01 > tol keeps it running; converges at 3",
           "elbo", 10, c(0, 0, 0), far(3), lambda = c(0, 0.01, 0)),
  run_case("elbo-stale-reason", c("elbo", "nonfinite", "lambda", "history"),
           paste("NaN at 2 sends iterations 2 and 3 to the PIP rule; at 3 a fixed point is blocked",
                 "by lambda_bias_diff 0.01, which sets the reason; the ELBO rule converges at 4",
                 "and leaves that reason in place"),
           "elbo", 10, c(0, NaN, 5, 5), list(M[[1]], M[[2]], M[[2]], M[[3]]),
           lambda = c(0, 0, 0.01, 0)),
  run_case("elbo-lambda-equals-tol", c("elbo", "lambda", "threshold"),
           "lambda_bias_diff exactly tol does not block convergence",
           "elbo", 10, c(0, 0), far(2), lambda = c(0, 1e-3)),

  # PIP rule and short cycles (R/susie_utils.R:298-363).
  run_case("pip-fixed-point", c("pip"), "a2 = a1 is a lag-1 fixed point at iteration 2",
           "pip", 10, rep(0, 2), list(M[[1]], M[[1]])),
  run_case("pip-diff-equals-tol", c("pip", "threshold"),
           "state diff exactly tol = 2^-10 is not converged; 2^-10 - 2^-20 then converges",
           "pip", 10, rep(0, 3),
           list(M[[1]], nudge(M[[1]], t10), nudge(M[[1]], t10 + t10 - 2^-20)), tol = t10),
  run_case("pip-dominated", c("pip"),
           "max |d alpha| 6e-4 < tol but max |d PIP| 1.2e-3 >= tol, so no convergence until a fixed point",
           "pip", 10, rep(0, 3), list(pd0, pd1, pd1)),
  run_case("pip-v-pruned", c("pip", "prune"),
           "as pip-dominated, but V[2] = 0 drops effect 2 from the PIP, so it converges at 2",
           "pip", 10, rep(0, 3), list(pd0, pd1, pd1), V = c(1, 0)),
  run_case("pip-null-column", c("pip", "prune"),
           "as pip-dominated, but null_index = 3 drops the moving column from the PIP",
           "pip", 10, rep(0, 3), list(pd0, pd1, pd1), null_index = 3L),
  run_case("pip-cycle-lag2", c("pip", "cycle"), "a3 = a1: lag-2 cycle, alpha = (a2 + a3) / 2",
           "pip", 10, rep(0, 3), c(far(2), far(1))),
  run_case("pip-cycle-lag3", c("pip", "cycle"), "a4 = a1: lag-3 cycle, alpha = (a2 + a3 + a4) / 3",
           "pip", 10, rep(0, 4), c(far(3), far(1))),
  run_case("pip-cycle-lag4", c("pip", "cycle"), "a5 = a1: lag-4 cycle",
           "pip", 10, rep(0, 5), c(far(4), far(1))),
  run_case("pip-cycle-lag5", c("pip", "cycle"), "a6 = a1: lag-5 cycle, the longest the window allows",
           "pip", 10, rep(0, 6), c(far(5), far(1))),
  run_case("pip-cycle-lag6-missed", c("pip", "cycle", "max_iter"),
           "a7 = a1 is a lag-6 repeat, beyond the window of 5; max_iter 7 ends unconverged",
           "pip", 7, rep(0, 7), c(far(6), far(1))),
  run_case("pip-cycle-minimal-lag", c("pip", "cycle"),
           paste("a5 is within tol of both a3 (lag 2) and a2 (lag 3), and a2, a3 are 1.2e-3 apart;",
                 "the shortest lag wins: alpha = (a4 + a5) / 2"),
           "pip", 10, rep(0, 5),
           list(M[[3]], nudge(M[[1]], -6e-4), nudge(M[[1]], 6e-4), M[[2]], M[[1]])),
  run_case("pip-cycle-equals-tol", c("pip", "cycle", "threshold", "max_iter"),
           "lag-2 diff exactly tol = 2^-10 is not a cycle; max_iter 3 ends unconverged",
           "pip", 3, rep(0, 3), list(M[[1]], M[[2]], nudge(M[[1]], t10)), tol = t10),
  run_case("pip-init-alpha-not-in-history", c("pip", "history"),
           paste("a2 equals the initial alpha. History starts at iteration 2 with a1 only, so this is",
                 "not a lag-2 cycle; a3 = a1 is one"),
           "pip", 10, rep(0, 3), list(M[[1]], M[[2]], M[[1]]), alpha0 = M[[2]]),
  run_case("pip-lambda-after-average", c("pip", "cycle", "lambda", "history"),
           paste("lag-2 cycle at 3 is averaged, but lambda_bias_diff 0.01 un-converges it: the",
                 "average stays in alpha and in the history; a5 = a4 converges"),
           "pip", 10, rep(0, 5), list(M[[1]], M[[2]], M[[1]], M[[3]], M[[3]]),
           lambda = c(0, 0, 0.01, 0, 0)),
  run_case("pip-history-stores-pip", c("pip", "history", "prune"),
           paste("V[2] drops to 0 at iteration 3 while a3 = a2. R compares the new PIP with the PIP",
                 "stored at iteration 2, under the old V, so lag 1 is not a fixed point; at 4 the",
                 "stored PIP was taken under the new V and a4 = a3 converges"),
           "pip", 10, rep(0, 4), list(M[[1]], M[[2]], M[[2]], M[[2]]),
           Vs = list(c(1, 1), c(1, 1), c(1, 0), c(1, 0))),
  run_case("elbo-history-init-current-v", c("elbo", "nonfinite", "history", "prune"),
           paste("NaN at iteration 3 starts the history with prev_alpha, whose PIP is taken under",
                 "iteration 3's V (V[2] = 0); a3 = a2, so it is a fixed point"),
           "elbo", 10, c(0, 1, NaN), list(M[[1]], M[[2]], M[[2]]),
           Vs = list(c(1, 1), c(1, 1), c(1, 0))),
  run_case("pip-nan-elbo-no-message", c("pip", "nonfinite", "message"),
           "convergence_method pip ignores the ELBO, so a NaN ELBO emits no message",
           "pip", 10, c(NaN, NaN), list(M[[1]], M[[1]])),
  run_case("pip-elbo-decrease-silent", c("pip", "message"),
           "convergence_method pip never reads the ELBO, so a drop of 1 emits no decrease message",
           "pip", 10, c(0, -1, -1), list(M[[1]], M[[2]], M[[2]])),
  run_case("pip-never-converges", c("pip", "max_iter"),
           "five far-apart alphas; max_iter 5 ends unconverged with the warning",
           "pip", 5, rep(0, 5), far(5)),
  run_case("pip-window-2", c("pip", "cycle", "internal"),
           "pip_stall_window = 2 (not settable through susie()): a lag-3 repeat is missed",
           "pip", 4, rep(0, 4), c(far(3), far(1)), window = 2L)
)

out <- list(
  format = "susie-formal-ibss-control", format_version = 1L,
  generator = "formal/vectors/gen_ibss_control.R",
  f64 = "16 hex digits: the IEEE 754 binary64 bit pattern, most significant byte first",
  oracle = golden_oracle_info(),
  cases = cases
)
dir.create("out", showWarnings = FALSE)
jsonlite::write_json(out, "out/ibss_control.json", auto_unbox = TRUE, pretty = TRUE,
                     null = "null", digits = NA)
cat("ibss_control:", length(cases), "cases\n", file = stderr())
