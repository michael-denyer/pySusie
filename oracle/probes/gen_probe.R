# Writes inputs and R's results for the x87 probe. No libm calls in the Brent objective,
# so the probe (static musl) and R (glibc) evaluate it identically.
hex <- function(v) vapply(as.double(v), function(x) paste(rev(as.character(writeBin(x, raw()))), collapse = ""), "")
line <- function(key, ...) paste(c(key, ...), collapse = " ")
set.seed(11)
x <- rnorm(5000) * 10^runif(5000, -6, 6)
X <- matrix(rnorm(2000 * 40) * 10^runif(2000 * 40, -5, 5), 2000)
pv <- runif(300, 0.5, 1.5)
X2 <- matrix(rnorm(300 * 60), 300); y2 <- rnorm(300); b2 <- rnorm(60)
out <- c(
  line("X2", nrow(X2), ncol(X2), hex(X2)),
  line("y2", length(y2), hex(y2)),
  line("b2", length(b2), hex(b2)),
  line("Xty", hex(crossprod(X2, y2))),
  line("Xb", hex(X2 %*% b2)),
  line("XtX", hex(crossprod(X2))),
  line("x", length(x), hex(x)),
  line("X", nrow(X), ncol(X), hex(X)),
  line("pv", length(pv), hex(pv)),
  line("sum", hex(sum(x))),
  line("mean", hex(mean(x))),
  line("colSums", hex(colSums(X))),
  line("colMeans", hex(colMeans(X))),
  line("cumsum", hex(cumsum(x))),
  line("prod", hex(prod(pv)))
)
for (k in 1:400) {
  a <- runif(1, -28, 13); s <- runif(1, 0.05, 5); m <- runif(1, 0, 3); b <- runif(1, -20, 10)
  tol <- if (k %% 2) sqrt(.Machine$double.eps) else .Machine$double.eps^0.25
  xs <- numeric()
  f <- function(x) { xs <<- c(xs, x); d <- x - a; e <- x - b; d * d * s + e * e * e * e * m * 1e-3 }
  res <- optim(par = 0, fn = f, method = "Brent", lower = -30, upper = 15, control = list(reltol = tol))
  out <- c(out, line("brent", hex(c(a, s, m, b, tol, res$par)), length(xs), hex(xs)))
}
dir.create("out/probe", recursive = TRUE, showWarnings = FALSE)
writeLines(out, "out/probe/data.txt")
cat(R.version.string, R.version$platform, "| long double bytes", .Machine$sizeof.longdouble,
    "| BLAS", extSoftVersion()[["BLAS"]], "| LAPACK", La_library(), "\n")
cat("CFLAGS:", system("R CMD config CFLAGS", intern = TRUE), "| FFLAGS:", system("R CMD config FFLAGS", intern = TRUE), "\n")
cat("glibc:", system("ldd --version | head -1", intern = TRUE), "\n")
