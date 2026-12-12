# The macOS arm64 oracle's identity, sourced by oracle/R/identity.R when R runs on Darwin. It
# replaces the Linux functions that read ldd, /etc/os-release and /proc/cpuinfo.
#
# Checked lines: R, platform, the macOS version and build (which pin Apple's libm, part of
# libSystem in the dyld shared cache, so no file of it can be hashed), sizeof(long double), the
# BLAS and LAPACK in use, the RNG kind, R's compiler flags, the clang that built susieR, the
# susieR commit, every package version on susieR's dependency path, the BLAS that each package
# shared library binds its BLAS symbols to, and the SHA-256 of libR, the BLAS, LAPACK, R's
# LAPACK module and every package shared library loaded with the oracle's packages.

oracle_lock_file <- "oracle/macos/oracle.lock"

oracle_os <- function() {
  v <- function(key) system2("sw_vers", key, stdout = TRUE)
  paste("macOS", v("-productVersion"), v("-buildVersion"))
}

# Which library each shared object takes its BLAS and LAPACK symbols from, as the linker
# recorded it. A package linked while lib/libRblas.dylib pointed at vecLib binds them to
# Accelerate, which DYLD_LIBRARY_PATH cannot redirect.
oracle_blas_binding <- function(path) {
  out <- system2("nm", c("-m", "-u", shQuote(path)), stdout = TRUE)
  from <- sub("^.* \\(from ([^)]+)\\)$", "\\1",
              grep("from (Accelerate|libRblas|libRlapack)", out, value = TRUE))
  if (length(from)) paste(sort(unique(from), method = "radix"), collapse = ",") else "none"
}

# The compiler of R's libRlapack, from the DW_AT_producer of its dSYM: CRAN builds it with GNU
# Fortran, whose version decides the bits of the routines crates/susie-lapack compiles.
oracle_lapack_fc <- function() {
  dsym <- file.path(R.home("lib"), "libRlapack.dylib.dSYM")
  producers <- system2("dwarfdump", c("--debug-info", shQuote(dsym)), stdout = TRUE)
  producers <- grep("DW_AT_producer", producers, value = TRUE)
  producers <- unique(sub('.*\\("(GNU Fortran[^ ]* [0-9.]+).*', "\\1", producers))
  if (length(producers) != 1L) stop("oracle: libRlapack has producers ", toString(producers))
  producers
}

oracle_identity <- function() {
  pkgs <- oracle_packages()
  for (p in pkgs) loadNamespace(p)
  blas <- extSoftVersion()[["BLAS"]]
  reference <- file.path(R.home("lib"), "libRblas.0.dylib")
  if (!identical(unname(tools::sha256sum(blas)), unname(tools::sha256sum(reference))))
    stop("oracle: the BLAS in use, ", blas, ", is not ", reference)
  settings <- c(
    paste("r_version", R.version.string),
    paste("platform", R.version$platform),
    paste("os", oracle_os()),
    paste("sizeof_longdouble", .Machine$sizeof.longdouble),
    paste("blas", "libRblas.0.dylib (reference BLAS, loaded from a copy)"),
    paste("lapack", La_library()),
    paste("lapack_version", La_version()),
    paste("lapack_fc", oracle_lapack_fc()),
    paste("rng_kind", paste(RNGkind(), collapse = " ")),
    paste("cflags", oracle_config("CFLAGS")),
    paste("cxxflags", oracle_config("CXXFLAGS")),
    paste("fflags", oracle_config("FFLAGS")),
    paste("susier_cxx", system2("clang++", "--version", stdout = TRUE)[1]),
    paste("susier_sha", readLines(file.path(Sys.getenv("SUSIE_SUSIER_SRC", "/opt/susieR-src"), "SHA"), n = 1L))
  )
  dlls <- getLoadedDLLs()
  dll_paths <- Filter(function(p) startsWith(p, "/"), vapply(dlls, function(d) d[["path"]], ""))
  missing <- setdiff(oracle_named_libs, names(dll_paths))
  if (length(missing)) stop("oracle: expected shared libraries are not loaded: ", toString(missing))
  core <- c(file.path(R.home("lib"), c("libR.dylib", "libRlapack.dylib")),
            file.path(R.home("modules"), "lapack.so"), reference)
  objects <- sort(unique(normalizePath(c(core, unname(dll_paths)))), method = "radix")
  # Shared objects are named by where they sit, so the lock does not depend on the scratch paths
  # oracle/macos/setup.sh writes to.
  label <- function(p) {
    p <- sub(paste0("^", normalizePath(R.home()), "/"), "R_HOME/", p)
    sub("^.*/([^/]+)/(libs?)/([^/]+)$", "\\1/\\2/\\3", p)
  }
  c(
    settings,
    paste("package", pkgs, vapply(pkgs, function(p) utils::packageDescription(p, fields = "Version"), "")),
    paste("binds", vapply(objects, oracle_blas_binding, ""), vapply(objects, label, "")),
    paste("sha256", unname(tools::sha256sum(objects)), vapply(objects, label, ""))
  )
}

oracle_cpu_flags <- function() {
  system2("sysctl", c("-n", "machdep.cpu.brand_string"), stdout = TRUE)
}

oracle_lock_text <- function(checked) {
  c("# pySusie macOS arm64 oracle lock. Regenerate with: oracle/macos/run.sh oracle/manifest.R --write",
    "# Lines starting with '#' are provenance and are not checked.",
    "# lapack_source R-4.5.2.tar.gz from CRAN, 40546249 bytes, computed; CRAN publishes none:",
    "#   md5 11dcc10582f785990e0495642277e3e0",
    "#   sha256 0d71ff7106ec69cd7c67e1e95ed1a3cee355880931f2eb78c530014a9e379f20",
    "#   crates/susie-lapack/fortran-macos is oracle/macos/extract_lapack.py's output from it",
    "# oracle/macos/setup.sh builds irlba and mixsqp from these sources, as the Linux oracle has them,",
    "# with R's flags plus -ffp-contract=off; SHA-256 computed, CRAN publishes none:",
    "# source irlba_2.3.7.tar.gz sha256 33acd384832443df378c2e906440a90a1928f79a57ef324852f0fe846ff66899",
    "#   https://cran.r-project.org/src/contrib/Archive/irlba/irlba_2.3.7.tar.gz",
    "# source mixsqp_0.3-54.tar.gz sha256 f7d0de918a221c58b3618dc3290a0ebe052256999ee3be35a19384f26b1dfb8e",
    "#   https://cran.r-project.org/src/contrib/mixsqp_0.3-54.tar.gz, or src/contrib/Archive/mixsqp/",
    "# source RcppArmadillo sha256 cd26dfd079e93be6e64f4980fbd649a4524023d16bb4b3d4c156bf5f88c67cd4",
    "#   DESCRIPTION and include/ of RcppArmadillo 15.2.3-1 from the Linux oracle image, whose headers",
    "#   mixsqp is compiled against; the SHA-256 is setup.sh's digest of the tree",
    oracle_departures(checked),
    checked)
}

# The package versions that differ from the Linux oracle's lock, one provenance line each.
oracle_departures <- function(checked) {
  versions <- function(lines) {
    lines <- grep("^package ", lines, value = TRUE)
    stats::setNames(sub("^package \\S+ ", "", lines), sub("^package (\\S+) .*", "\\1", lines))
  }
  linux <- versions(readLines("oracle/oracle.lock"))
  macos <- versions(checked)
  both <- intersect(names(macos), names(linux))
  differ <- both[macos[both] != linux[both]]
  sprintf("# departs from oracle/oracle.lock: %s %s (Linux %s)", differ, macos[differ], linux[differ])
}

# The cases whose outcome differs on this oracle. On the clustered 1000 by 1000 matrix the Linux
# oracle's dgesdd stops R with an error code; this one converges.
oracle_expect_overrides <- list("error-dgesdd-cluster-1000" = "value")
