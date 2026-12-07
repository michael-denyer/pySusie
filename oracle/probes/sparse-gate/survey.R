# Which Matrix methods and compiled entry points each sparse call in susie() reaches.
#
#   oracle/run.sh oracle/probes/sparse-gate/survey.R
#
# Writes out/sparse-gate-survey.txt: the dispatched method of every call, the .Call targets in its
# body, and what each sparse class a user can pass becomes on susie()'s path.
suppressPackageStartupMessages({ library(Matrix); library(susieR) })
out <- file("out/sparse-gate-survey.txt", "w")
say <- function(...) cat(..., "\n", sep = "", file = out)
show_method <- function(label, f, sig) {
  m <- tryCatch(selectMethod(f, sig), error = function(e) NULL)
  say("== ", label, ": ", f, "(", paste(sig, collapse = ", "), ")")
  if (is.null(m)) { say("  no method"); return(invisible()) }
  say("  defined for: ", paste(m@defined, collapse = ", "))
  body <- deparse(m@.Data)
  for (l in body) say("  | ", l)
}
say("R ", R.version.string, "; Matrix ", as.character(packageVersion("Matrix")),
    "; susieR ", as.character(packageVersion("susieR")))
say("Matrix.so: ", system.file("libs", "Matrix.so", package = "Matrix"))

show_method("compute_Xb", "tcrossprod", c("dgCMatrix", "matrix"))
show_method("compute_Xty", "crossprod", c("numeric", "dgCMatrix"))
show_method("compute_MXt", "%*%", c("dgCMatrix", "matrix"))
show_method("compute_MXt t()", "t", "dgeMatrix")
show_method("compute_colSds/colMeans", "colMeans", "dgCMatrix")
show_method("colSums", "colSums", "dgCMatrix")
show_method("summary", "summary", "dgCMatrix")
show_method("anyNA", "anyNA", "dgCMatrix")
show_method("cbind null column", "cbind2", c("dgCMatrix", "numeric"))
show_method("row subset", "[", c("dgCMatrix", "numeric", "missing", "logical"))
for (f in c("tcrossprod", "crossprod")) {
  say("== R function ", f, " in Matrix namespace")
  for (l in deparse(get(f, asNamespace("Matrix")))) say("  | ", l)
}
say("== Matrix:::.sparse.colSums? ", exists(".sparse.colSums", asNamespace("Matrix")))

# Internal functions the methods may call.
ns <- asNamespace("Matrix")
for (nm in c(".tcrossprod", ".crossprod", "..sparse.colSums", ".m.mult.dgC", "matmult")) {
  if (exists(nm, ns, inherits = FALSE)) {
    say("== Matrix:::", nm)
    for (l in deparse(get(nm, ns))) say("  | ", l)
  }
}

# What classes of sparse input look like on susie()'s path.
set.seed(1)
n <- 30; p <- 12
dense <- matrix(rnorm(n * p), n, p)
dense[abs(dense) < 0.8] <- 0
y <- rnorm(n)
gC <- as(dense, "CsparseMatrix")
inputs <- list(
  dgCMatrix = gC,
  dgTMatrix = as(gC, "TsparseMatrix"),
  dgRMatrix = as(gC, "RsparseMatrix"),
  lgCMatrix = as(gC != 0, "CsparseMatrix"),
  ngCMatrix = as(as(gC != 0, "CsparseMatrix"), "nMatrix"),
  dsCMatrix = forceSymmetric(crossprod(gC)),
  ddiMatrix = Diagonal(p, 2)
)
for (nm in names(inputs)) {
  X <- inputs[[nm]]
  say("== class ", nm, ": class ", class(X), "; is sparseMatrix ", inherits(X, "sparseMatrix"),
      "; nrow ", nrow(X))
  yy <- if (nrow(X) == n) y else y[seq_len(nrow(X))]
  r <- tryCatch({
    f <- withCallingHandlers(susie(X, yy, L = 3, max_iter = 5),
                             warning = function(w) invokeRestart("muffleWarning"))
    paste("fit; elbo", format(tail(f$elbo, 1), digits = 17))
  }, error = function(e) paste("error:", conditionMessage(e)))
  say("  susie: ", r)
  for (call in c("compute_Xb", "compute_Xty")) {
    v <- tryCatch({
      Xa <- X
      attr(Xa, "scaled:center") <- rep(0.1, ncol(X)); attr(Xa, "scaled:scale") <- rep(2, ncol(X))
      r <- if (call == "compute_Xb") susieR:::compute_Xb(Xa, seq_len(ncol(X)) / 7)
           else susieR:::compute_Xty(Xa, yy)
      paste(class(r), length(r))
    }, error = function(e) paste("error:", conditionMessage(e)))
    say("  ", call, ": ", v)
  }
  for (g in c("colMeans", "colSums")) {
    m <- tryCatch(selectMethod(g, class(X)), error = function(e) NULL)
    say("  ", g, " method defined for: ", if (is.null(m)) "none" else paste(m@defined, collapse = ","))
  }
}

# Explicit zeros and unsorted or duplicated indices.
X0 <- gC
X0@x[1] <- 0
say("== explicit zero: validObject ", isTRUE(validObject(X0, test = TRUE)), "; nnz ", length(X0@x))
Xu <- tryCatch(new("dgCMatrix", i = c(2L, 0L, 1L), p = c(0L, 2L, 3L), x = c(1, 2, 3), Dim = c(3L, 2L)),
               error = function(e) conditionMessage(e))
say("== unsorted (new): ", if (is.character(Xu)) Xu else "accepted")
# Slot assignment skips validity; what does susie() do with such an object?
Xu <- gC
Xu@i[1:2] <- rev(Xu@i[1:2]); Xu@x[1:2] <- rev(Xu@x[1:2])
say("== unsorted (slot surgery): validObject ", format(validObject(Xu, test = TRUE)))
r <- tryCatch({ f <- suppressWarnings(susie(Xu, y, L = 3, max_iter = 5)); "fit" },
              error = function(e) paste("error:", conditionMessage(e)))
say("  susie: ", r)
Xd <- tryCatch(new("dgCMatrix", i = c(0L, 0L, 1L), p = c(0L, 2L, 3L), x = c(1, 2, 3), Dim = c(3L, 2L)),
               error = function(e) conditionMessage(e))
say("== duplicated (new): ", if (is.character(Xd)) Xd else format(validObject(Xd, test = TRUE)))
Xs <- sparseMatrix(i = c(1, 1, 2), j = c(1, 1, 2), x = c(1, 2, 3), dims = c(3, 2))
say("== duplicated (sparseMatrix): class ", class(Xs), "; x ", paste(Xs@x, collapse = " "))
Xt <- sparseMatrix(i = c(1, 1, 2), j = c(1, 1, 2), x = c(1, 2, 3), dims = c(3, 2), repr = "T")
say("== duplicated (triplet): class ", class(Xt), "; x ", paste(Xt@x, collapse = " "))
close(out)
