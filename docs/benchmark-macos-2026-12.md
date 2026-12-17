# macOS SuSiE-RSS benchmark, 2026-12-17

Measured on an Apple M5 Pro with 64 GiB RAM, macOS 27.3 arm64, R 4.5.2 using its
single-threaded reference BLAS, susieR 2.0.0, Python 3.12.13 and NumPy 2.5.5. pySusie was
built in release mode from commit `a8489a50419fec3c8b8d1f772bbc92630fc92152` (version 0.3.0).
The build used GNU Fortran 14.2.0 and rust-lld with the macOS 26.5 SDK.

The input is the seeded `sim5000` case in [oracle/sumstats/perf.R](../oracle/sumstats/perf.R):
600 samples, 5,000 variants, three simulated effects and `L = 10`. Both processes loaded the
same binary input. Each measurement used a fresh process, performed one untimed fit, then timed
a second fit. `/usr/bin/time -l` measured peak resident set size over the whole process,
including input loading and both fits. Runs were interleaved in R/Python order, seven pairs for
each Python thread setting. The R and Python fits both took three iterations and reported final
ELBO `-767.6314741411893` in every run. This check is not a full output parity test.

| pySusie threads | Run | susieR seconds | pySusie seconds | susieR peak MiB | pySusie peak MiB |
|---|---:|---:|---:|---:|---:|
| Default | 1 | 1.3300 | 0.1705 | 1339.4 | 432.4 |
| Default | 2 | 1.3130 | 0.1713 | 1394.2 | 420.7 |
| Default | 3 | 1.4100 | 0.1710 | 1427.6 | 420.6 |
| Default | 4 | 1.3010 | 0.1674 | 1372.2 | 422.5 |
| Default | 5 | 1.2960 | 0.1984 | 1401.3 | 423.5 |
| Default | 6 | 1.3070 | 0.1665 | 1406.1 | 420.6 |
| Default | 7 | 1.2980 | 0.1803 | 1415.4 | 420.5 |
| 1 | 1 | 1.3520 | 0.2404 | 1416.7 | 420.4 |
| 1 | 2 | 1.4180 | 0.2259 | 1440.0 | 420.4 |
| 1 | 3 | 1.3980 | 0.2163 | 1405.0 | 420.2 |
| 1 | 4 | 1.2780 | 0.2102 | 1436.4 | 420.4 |
| 1 | 5 | 1.2790 | 0.2125 | 1439.0 | 420.2 |
| 1 | 6 | 1.3500 | 0.2182 | 1484.1 | 420.2 |
| 1 | 7 | 1.2930 | 0.2113 | 1443.1 | 420.3 |

## Reproduction

Build the wheel with [oracle/macos/wheel.sh](../oracle/macos/wheel.sh) and set up the pinned
macOS oracle as described in the [build guide](build-and-validation.md). Use the macOS reference
BLAS wrapper and generate the input once outside the measured processes:

```sh
oracle/macos/rref.sh -f oracle/sumstats/perf.R --args sim5000 /tmp/susie-bench-input
```

For the R measurement, run the following script with
`/usr/bin/time -l oracle/macos/rref.sh -f <script>`:

```r
suppressPackageStartupMessages(library(susieR))
d <- "/tmp/susie-bench-input"
n <- as.integer(readLines(file.path(d, "n.txt")))
z <- readBin(file.path(d, "z.f64"), "double", n = 5000L, size = 8L, endian = "little")
R <- readBin(file.path(d, "R.f64"), "double", n = length(z)^2, size = 8L, endian = "little")
dim(R) <- c(length(z), length(z))
fit_once <- function() suppressMessages(susie_rss(z, R, n = n, L = 10))
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
cat(sprintf("seconds %.4f, iterations %d, ELBO %.17g\n", elapsed, fit$niter, tail(fit$elbo, 1)))
```

For Python, run [oracle/python/perf.py](../oracle/python/perf.py) from outside the checkout
using the wheel environment and the same input directory, also under `/usr/bin/time -l`. For
the single-thread measurements, pass `n_threads=1` to its `pysusie.susie_rss` call. The default
thread budget allows all available cores. Alternate the R and Python runs and take the median
for each metric. Times exclude input loading; process peaks do not.
