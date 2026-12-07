# Shows what susieR does with the slot priors the port refuses and no corpus case can lock:
# a skip threshold that is NaN on a later sweep, a prior with one parameter that is not finite,
# starting weights outside 0 to 1, and a c_hat_init or skip multiplier that is a string, NULL or
# a vector. Each line gives the call and either susieR's error or a summary of the fit. The last
# lines give R's comparison of each of 35 strings with 0.
# Run: oracle/run.sh oracle/probes/slot-refusals.R   (writes out/slot-refusals.txt)

suppressPackageStartupMessages(library(susieR))
out <- file("/work/out/slot-refusals.txt", "w")
say <- function(...) { line <- paste0(...); writeLines(line, out); message(line) }

set.seed(1)
n <- 100
p <- 50
X <- matrix(rnorm(n * p), n, p)
beta <- rep(0, p)
beta[c(3, 17, 40)] <- c(1, -1, 0.8)
y <- drop(X %*% beta + rnorm(n))

probe <- function(label, prior, ...) {
  warned <- character()
  fit <- withCallingHandlers(
    tryCatch(suppressMessages(susie(X, y, L = 5, slot_prior = prior, ...)),
             error = function(e) conditionMessage(e)),
    warning = function(w) {
      warned <<- c(warned, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  result <- if (is.character(fit)) {
    paste0("error: ", fit)
  } else {
    paste0("fit: niter ", fit$niter, ", converged ", fit$converged,
           ", elbo ", format(tail(fit$elbo, 1), digits = 17),
           ", slot_weights ", paste(format(fit$slot_weights, digits = 6), collapse = " "),
           ", any NaN in alpha ", anyNA(fit$alpha), ", any NaN in pip ", anyNA(fit$pip))
  }
  say(label, " => ", result)
  if (length(warned)) say("  warnings: ", paste(unique(warned), collapse = " | "))
}

bb <- slot_prior_betabinom
po <- slot_prior_poisson
probe("betabinom(1, 0.3, skip 0.5), max_iter 1", bb(1, 0.3, skip_threshold_multiplier = 0.5),
      max_iter = 1)
probe("betabinom(1, 0.3, skip 0.5)", bb(1, 0.3, skip_threshold_multiplier = 0.5))
probe("betabinom(Inf, 1)", bb(Inf, 1))
probe("betabinom(1, Inf)", bb(1, Inf))
probe("betabinom(Inf, Inf)", bb(Inf, Inf))
probe("poisson(C = Inf)", po(C = Inf))
probe("poisson(C = 1, nu = Inf)", po(C = 1, nu = Inf))
probe("poisson(C = Inf, batch)", po(C = Inf, update_schedule = "batch"))
probe("poisson(C = 1, nu = Inf, batch)", po(C = 1, nu = Inf, update_schedule = "batch"))
probe("betabinom(c_hat_init above 1)", bb(c_hat_init = c(1.5, 0.2, 0.2, 0.2, 0.2)))
probe("betabinom(c_hat_init far above 1)", bb(c_hat_init = c(10, 10, 10, 10, 10)))
probe("poisson(2, c_hat_init above 1)", po(2, c_hat_init = c(1.5, 0.2, 0.2, 0.2, 0.2)))
probe("poisson(2, c_hat_init far above 1, batch)",
      po(2, update_schedule = "batch", c_hat_init = c(10, 10, 10, 10, 10)))
probe("betabinom(c_hat_init below 0)", bb(c_hat_init = c(-0.5, 0.2, 0.2, 0.2, 0.2)))

# The constructors store c_hat_init and skip_threshold_multiplier, and only the fit reads them.
# c_hat_init counts only at length L, here 5, and `skip_threshold_multiplier > 0` sorts a
# string against "0" in R's collation before the product. The last lines show that collation.
probe("betabinom()", bb())
probe("betabinom(c_hat_init 'x')", bb(c_hat_init = "x"))
probe("poisson(2)", po(2))
probe("poisson(2, c_hat_init c('x', 'y'))", po(2, c_hat_init = c("x", "y")))
probe("betabinom(c_hat_init five strings)", bb(c_hat_init = rep("0.5", 5)))
probe("poisson(2, c_hat_init five strings)", po(2, c_hat_init = rep("0.5", 5)))
probe("betabinom(c_hat_init five logicals)", bb(c_hat_init = c(TRUE, FALSE, TRUE, FALSE, TRUE)))
for (skip in list("0", "-1", "", "0.0", "0.5", "x", "@", NULL, c(0.5, 0.5), TRUE, NA))
  probe(paste0("betabinom(skip ", deparse(skip), ")"), bb(skip_threshold_multiplier = skip))
for (s in c("", "0", "00", "0.0", "0 ", "-1", "-0", " 5", "+1", ".5", "!", "\"", "#", "$", "%",
            "&", "'", "(", ")", "*", ",", "-", "/", "@", ":", "[", "~", "\t5", "A", "x",
            "é", "١", "\u00015", "0\u0001", "\u0001"))
  say("collation: ", deparse(s), " > 0 is ", s > 0)
close(out)
