# What susieR does with a value that is not one double for the arguments it tests with
# is.numeric() outside validate_and_override_params(), which oracle/probes/logical-options.R
# covers: the fits' null_weight, residual_variance, n and R_finite, susie_rss_lambda's
# prior_variance, the summary statistics z, bhat and shat, susie_rss_control()'s numbers and
# flags, susie_get_cs()'s thresholds, susie_post_outcome_configuration()'s and its summary's
# thresholds, the slot priors' arguments, model_init's V and sigma2, and the logical and string
# matrices X and R, where is.numeric() checks the panels. One line per call: the error, or "no error" with a
# fit's PIP sum. The pairs give two wrong arguments, which shows where each stop comes, and the
# names lines at the end say which options' names susieR keeps in what it returns.
# python/tests/test_numeric_arguments.py checks the port against these lines, and
# results/numeric-arguments.txt holds the standard output of the macOS arm64 run. Besides the
# platform line, the x86_64 Linux run prints one line differently, which the test holds.
# oracle/run.sh writes R's output to stderr, with susieR's HINT messages among its lines.
#   oracle/macos/rref.sh -f oracle/probes/numeric-arguments.R     (macOS arm64)
#   oracle/run.sh oracle/probes/numeric-arguments.R               (x86_64 Linux)
suppressPackageStartupMessages(library(susieR))
cat(R.version$platform, "susieR", as.character(packageVersion("susieR")), "\n")
# The data of oracle/probes/logical-options.R, without a random draw.
k <- 0:499
X <- matrix(((k * 37 + 11) %% 101) / 101 - 0.5, 50, 10)
X[, 2] <- X[, 1] + 1e-3 * X[, 3]
y <- X[, 1] + 0.5 * X[, 5] * X[, 6]
y2 <- X[, 1] + 0.3 * X[, 7]
n <- nrow(X)
Xc <- scale(X, scale = FALSE)
yc <- y - mean(y)
XtX <- crossprod(Xc)
Xty <- drop(crossprod(Xc, yc))
yty <- sum(yc^2)
R <- cor(X)
z <- drop(cor(X, y)) * sqrt(n)
nig <- list(estimate_residual_method = "NIG")
# Each entry is a function and its arguments, which the probed argument replaces or joins.
call_with <- function(f, base) {
  function(a) {
    # Replace whole values, NULL included; modifyList() would merge a list of panels.
    for (name in names(a)) base[name] <- list(a[[name]])
    do.call(f, base)
  }
}
ss_args <- list(XtX = XtX, Xty = Xty, yty = yty, n = n, L = 2)
rss_args <- list(z = z, R = R, n = n, L = 2)
entries <- list(
  "susie" = call_with(susie, list(X = X, y = y, L = 2)),
  "susie_ss" = call_with(susie_ss, ss_args),
  "susie_rss" = call_with(susie_rss, rss_args),
  "susie_rss, one panel" = call_with(susie_rss, modifyList(rss_args, list(R = list(R)))),
  "susie_rss, two panels" = call_with(susie_rss, modifyList(rss_args, list(R = list(R, R)))),
  "susie_rss_lambda" = call_with(susie_rss_lambda, c(rss_args, lambda = 0.1)),
  "susie_trendfilter" = call_with(susie_trendfilter, list(y = y, order = 0, L = 2)),
  "susie_auto" = call_with(susie_auto, list(X = X, y = y)),
  "susie_ss, NIG" = call_with(susie_ss, c(ss_args, nig)),
  "susie_rss, NIG" = call_with(susie_rss, c(rss_args, nig)),
  "susie_rss, no n" = call_with(susie_rss, list(z = z, R = R, L = 2)),
  "susie_rss, bhat" = call_with(susie_rss, list(bhat = z / 10, shat = rep(0.1, 10), R = R,
                                                n = n, L = 2)),
  "susie_rss, X" = call_with(susie_rss, list(z = z, X = X, n = n, L = 2)),
  "susie_rss_lambda, X" = call_with(susie_rss_lambda, list(z = z, X = X, n = n, L = 2,
                                                           lambda = 0.1)),
  "susie_rss, control" = function(a) {
    susie_rss(z = z, R = R, n = n, L = 2, control = do.call(susie_rss_control, a))
  },
  "susie_rss, control list" = function(a) susie_rss(z = z, R = R, n = n, L = 2, control = a),
  "susie_get_cs" = call_with(susie_get_cs, list(res = quote(fit), X = X)),
  "susie, model_init" = function(a) {
    init <- fit
    for (name in names(a)) init[name] <- list(a[[name]])
    susie(X, y, L = 2, model_init = init)
  },
  "susie_post_outcome_configuration" = call_with(susie_post_outcome_configuration,
                                                 list(input = quote(list(fit, fit2)))),
  "summary.susie_post_outcome_configuration" = call_with(summary, list(object = quote(config))),
  "slot_prior_betabinom" = call_with(slot_prior_betabinom, list()),
  "slot_prior_poisson" = call_with(slot_prior_poisson, list(C = 2)),
  "slot_prior_poisson, C" = call_with(slot_prior_poisson, list())
)
fit <- susie(X, y, L = 2)
fit2 <- susie(X, y2, L = 2)
config <- susie_post_outcome_configuration(list(fit, fit2))
plain <- c("susie", "susie_ss", "susie_rss", "susie_rss, one panel", "susie_rss, two panels",
           "susie_rss_lambda", "susie_trendfilter", "susie_auto")
control <- c("mixture_reference_p", "qc_eigen_tol_rel", "qc_eigen_tol_abs", "artifact_threshold",
             "sensitivity_threshold", "r_tol")
takes <- list(
  null_weight = plain,
  # susie_trendfilter and susie_auto set residual_variance themselves.
  residual_variance = setdiff(plain, c("susie_trendfilter", "susie_auto")),
  n = c("susie_ss", "susie_rss", "susie_rss, one panel", "susie_rss, two panels",
        "susie_rss_lambda", "susie_ss, NIG", "susie_rss, NIG"),
  R_finite = "susie_rss",
  prior_variance = "susie_rss_lambda",
  # Without n, z reaches the is.numeric() check unadjusted.
  z = c("susie_rss", "susie_rss_lambda", "susie_rss, no n"),
  bhat = "susie_rss, bhat",
  shat = "susie_rss, bhat",
  X = c("susie", "susie_rss, X", "susie_rss_lambda, X"),
  XtX = "susie_ss",
  R = c("susie_rss", "susie_rss, no n", "susie_rss, one panel", "susie_rss, two panels",
        "susie_rss_lambda"),
  prior_tol = "susie",
  # The fits pass min_abs_corr and median_abs_corr to susie_get_cs().
  min_abs_corr = c(plain, "susie_get_cs"),
  median_abs_corr = c(plain, "susie_get_cs"),
  cs_extension_corr = "susie_get_cs",
  n_purity = "susie_get_cs",
  prob_thresh = c("susie_post_outcome_configuration", "summary.susie_post_outcome_configuration"),
  single_effect_lfsr_cutoff = "susie_post_outcome_configuration",
  p1 = "susie_post_outcome_configuration",
  p2 = "susie_post_outcome_configuration",
  p12 = "susie_post_outcome_configuration",
  ambiguous_lower = "summary.susie_post_outcome_configuration",
  a_beta = "slot_prior_betabinom",
  b_beta = "slot_prior_betabinom",
  nu = "slot_prior_poisson",
  C = "slot_prior_poisson, C"
)
for (name in c(control, "check_input", "check_prior")) {
  takes[[name]] <- c("susie_rss, control", "susie_rss, control list")
}
for (name in c("V", "sigma2")) takes[[name]] <- "susie, model_init"
# Each value is the R source the line prints. z, bhat and shat also take a logical vector and a
# string vector of the right length, n a second string, which R compares with 1 as a string, and
# X, XtX and R a logical and an integer matrix. The scalar options below also take a missing
# double, a double vector of length 0 and a named double.
values <- c("TRUE", "FALSE", '"0.5"', "c(0.5, 0.5)", "NULL")
extra <- list(
  z = c("rep(TRUE, 10)", 'rep("0.5", 10)'),
  bhat = c("rep(TRUE, 10)", 'rep("0.5", 10)'),
  shat = c("rep(TRUE, 10)", 'rep("0.5", 10)'),
  V = "numeric(0)",
  sigma2 = "numeric(0)",
  n = '"50"'
)
for (name in c("null_weight", "residual_variance", "n", "R_finite", "prior_variance",
               "min_abs_corr", "prior_tol", "mixture_reference_p", "r_tol")) {
  extra[[name]] <- c(extra[[name]], "NA_real_", "numeric(0)", "c(a = 0.5)")
}
matrices <- list(
  "susie" = c("X > 0", "(X > 0) + 0L", "matrix(as.character(X), 50)", "X[, 1]"),
  "susie_ss" = c("XtX > 0", "(XtX > 0) + 0L", "replace(XtX > 0, 2, !(XtX[2] > 0))",
                 "matrix(as.character(XtX), 10)"),
  "susie_rss, X" = c("X > 0", "(X > 0) + 0L", "matrix(as.character(X), 50)", "X[, 1]"),
  "susie_rss_lambda, X" = c("X > 0", "(X > 0) + 0L", "matrix(as.character(X), 50)",
                            "matrix(as.character(X[, -1]), 50)", "X[, 1]"),
  "susie_rss" = c("abs(R) > 0.5", "(abs(R) > 0.5) + 0L", "matrix(as.character(R), 10)", "R[, 1]"),
  "susie_rss, no n" = c("abs(R) > 0.5", "matrix(as.character(R), 10)",
                        "replace(matrix(as.character(R), 10), 2, \"0\")"),
  "susie_rss_lambda" = c("abs(R) > 0.5", "(abs(R) > 0.5) + 0L",
                         "replace(abs(R) > 0.5, 2, !(abs(R)[2] > 0.5))",
                         "matrix(as.character(R), 10)",
                         "replace(matrix(as.character(R), 10), 2, \"0\")",
                         "replace(abs(R) > 0.5, c(2, 11), NA)", "R[, 1]"),
  "susie_rss, one panel" = c("list(abs(R) > 0.5)", "list((abs(R) > 0.5) + 0L)",
                             "list(matrix(as.character(R), 10))"),
  "susie_rss, two panels" = c("list(R, abs(R) > 0.5)", "list(R, (abs(R) > 0.5) + 0L)",
                              "list(R, matrix(as.character(R), 10))", "list(R, R[, 1])")
)
# Two wrong arguments in one call, which shows where each stop comes.
pairs <- list(
  list("susie", "null_weight = TRUE", "prior_tol = -1"),
  list("susie", "null_weight = TRUE", 'estimate_prior_method = "bogus"'),
  list("susie", "residual_variance = TRUE", "prior_tol = -1"),
  list("susie", "residual_variance = TRUE", "null_weight = TRUE"),
  list("susie", "min_abs_corr = TRUE", "prior_tol = -1"),
  list("susie", "median_abs_corr = TRUE", "max_iter = -5"),
  list("susie_rss", "R_finite = \"0.5\"", "prior_tol = -1"),
  list("susie_rss", "R_finite = \"0.5\"", "null_weight = TRUE"),
  list("susie_rss, NIG", "n = TRUE", "prior_tol = -1"),
  list("susie_rss, NIG", "n = TRUE", "null_weight = TRUE"),
  list("susie_rss, two panels", 'n = "0.5"', "null_weight = TRUE"),
  list("susie_rss, two panels", 'n = "0.5"', 'R_mismatch = "bogus"'),
  list("susie_rss, bhat", "bhat = TRUE", "null_weight = TRUE"),
  list("susie_rss, bhat", "bhat = TRUE", "prior_tol = -1"),
  list("susie_rss_lambda", "prior_variance = TRUE", "prior_tol = -1"),
  list("susie_rss_lambda", "prior_variance = TRUE", "null_weight = TRUE"),
  list("susie_rss, control", "r_tol = TRUE", "mixture_reference_p = 2"),
  list("susie_rss, control", "artifact_threshold = TRUE", "r_tol = -1"),
  list("susie_rss, control", 'check_input = "0.5"', "r_tol = -1"),
  list("susie_rss, control", "check_prior = NULL", 'check_input = "0.5"'),
  list("susie_get_cs", "min_abs_corr = TRUE", "Xcorr = R"),
  list("susie_get_cs", "median_abs_corr = TRUE", "min_abs_corr = 2"),
  list("susie", "X = X > 0", 'unmappable_effects = "bogus"'),
  list("susie_rss, X", "X = X > 0", 'R_finite = "0.5"'),
  list("susie_rss, X", "X = X > 0", 'R_mismatch = "bogus"'),
  list("susie_rss", "R = list(R, abs(R) > 0.5)", "n = NULL"),
  list("susie_rss", "R = list(R, R[, -1])", "n = TRUE"),
  list("susie_rss", 'n = "50"', 'R_finite = "0.5"'),
  list("susie_rss, two panels", "z = rep(TRUE, 10)", 'z_method = "score"'),
  list("susie_rss", 'z = rep("0.5", 10)', 'z_method = "score"'),
  list("susie_rss, one panel", 'z = rep("0.5", 10)', 'z_method = "score"'),
  list("susie_rss, two panels", 'z = rep("0.5", 10)', 'z_method = "score"'),
  list("susie_rss, control list", 'mismatch_estimator = "bogus"', "r_tol = TRUE"),
  list("susie_rss", 'estimate_prior_method = "bogus"', "control = list(r_tol = TRUE)"),
  list("susie_rss", 'estimate_residual_method = "bogus"',
       "control = susie_rss_control(r_tol = TRUE)"),
  list("susie_rss", 'estimate_residual_method = "bogus"', "control = list(r_tol = TRUE)"),
  list("susie_rss", "R = abs(R) > 0.5", "maf = rep(0.3, 10)"),
  list("susie_rss", "R = matrix(as.character(R), 10)", "maf = rep(0.3, 10)"),
  list("susie_rss, no n", "R = abs(R) > 0.5", "maf = rep(0.3, 10)"),
  list("susie_rss, no n", "R = matrix(as.character(R), 10)", "maf = rep(0.3, 10)"),
  list("susie_rss, X", "X = X > 0", "maf = rep(0.3, 10)"),
  list("susie_rss_lambda, X", "X = matrix(as.character(X), 50)", "null_weight = TRUE")
)
outcome <- function(call) {
  tryCatch(
    suppressMessages(suppressWarnings({
      res <- call()
      # A fit's PIPs to six digits tell a fit from the fit of other values.
      if (inherits(res, "susie")) sprintf("no error, pip sum %s", format(signif(sum(res$pip), 6)))
      else "no error"
    })),
    error = function(e) paste("error:", conditionMessage(e))
  )
}
parsed <- function(source) eval(parse(text = source))
for (entry in names(entries)) {
  if (!entry %in% c("susie_rss, control list", "slot_prior_poisson, C"))
    cat(sprintf("%s: %s\n", entry, outcome(function() entries[[entry]](list()))))
  for (name in names(takes)) {
    if (!entry %in% takes[[name]]) next
    tried <- if (name %in% c("X", "XtX", "R")) matrices[[entry]] else c(values, extra[[name]])
    for (value in tried) {
      a <- setNames(list(parsed(value)), name)
      cat(sprintf("%s, %s = %s: %s\n", entry, name, value, outcome(function() entries[[entry]](a))))
    }
  }
}
# A pair's arguments go in unevaluated, as a call writes them, so a control = susie_rss_control()
# promise is forced where susie_rss() forces it.
for (pair in pairs) {
  a <- unlist(lapply(pair[-1], function(arg) as.list(str2lang(paste0("list(", arg, ")")))[-1]),
              recursive = FALSE)
  cat(sprintf("%s, %s: %s\n", pair[[1]], paste(pair[-1], collapse = " & "),
              outcome(function() entries[[pair[[1]]]](a))))
}
# Names: for each option given one valid value with a name, which fields of what susieR returns
# differ from the same call with the value unnamed, over every entry that returns without an
# error. python/susie_rs/_fit.py drops the names of exactly the options this calls dropped.
named <- c(list(null_weight = 0.5, scaled_prior_variance = 0.2, prior_variance = 50,
                residual_variance = 0.5, residual_variance_upperbound = 0.3,
                residual_variance_lowerbound = 0.01, prior_tol = 1e-9, tol = 1e-3,
                coverage = 0.95, min_abs_corr = 0.5, median_abs_corr = 0.5,
                greedy_lbf_cutoff = 0.1, cs_extension_corr = 0.9, n_purity = 100, n = 50,
                R_finite = 500, maf = rep(0.3, 10), prior_variance_grid = c(0.1, 1),
                mixture_weights = c(0.3, 0.7)), susie_rss_control()[control])
# mixture_weights weighs a grid, without which susieR ignores it.
companions <- list(mixture_weights = list(prior_variance_grid = c(0.1, 1)))
returned <- function(call) {
  tryCatch(suppressMessages(suppressWarnings(call())), error = function(e) NULL)
}
for (name in names(named)) {
  kept <- character(0)
  fits <- 0
  # The slot priors leave out, since R would match n to their nu.
  for (entry in setdiff(names(entries), c("susie_rss, control list", "slot_prior_betabinom",
                                          "slot_prior_poisson", "slot_prior_poisson, C"))) {
    given <- function(value) c(setNames(list(value), name), companions[[name]])
    plain_value <- returned(function() entries[[entry]](given(named[[name]])))
    if (is.null(plain_value)) next
    fits <- fits + 1
    value <- named[[name]]
    names(value) <- paste0("a", seq_along(value))
    with_names <- returned(function() entries[[entry]](given(value)))
    if (identical(with_names, plain_value)) next
    fields <- if (is.list(with_names) && is.list(plain_value) &&
                  identical(names(with_names), names(plain_value))) {
      names(plain_value)[!mapply(identical, with_names, plain_value)]
    } else {
      "the result"
    }
    kept <- c(kept, sprintf("%s by %s", paste(fields, collapse = " and "), entry))
  }
  cat(sprintf("names of %s: %s\n", name,
              if (length(kept)) paste("kept in", paste(kept, collapse = "; "))
              else sprintf("dropped in %d calls", fits)))
}
