#!/usr/bin/env bash
# PR8's perf probe: wall time and peak resident memory of
# susie_rss_lambda(z, R, n, lambda = "estimate", L = 10) at p = 1000 from the installed Python
# wheel and from the oracle, and of the eigendecomposition of R alone, interleaved one round
# each at a time in the same amd64 container. Fails when the two fits differ in iteration count
# or final ELBO, since the timings would then cover different work. Writes
# <report-dir>/perf-rss-lambda.json.
#
#   oracle/m2b/perf.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m2b/perf.sh <report-dir> [rounds]" "${2:-7}" "$@"
dump=/lanes-py/perf/rss-lambda

oracle_r oracle/m2b/perf.R "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/m2b/perf.R) || exit 1
  p=$(wheel_py oracle/m2b/perf.py "$dump") || exit 1
  perf_round "round $i" elbo oracle "$o" python "$p"
  keep oracle_eigen_seconds "$o"
  keep python_eigen_seconds "$p"
done
summarize oracle python oracle_eigen python_eigen
judge "fail when the Python median of the fit exceeds twice the oracle median" 'python_median <= 2 * oracle_median'
perf_write perf-rss-lambda \
  "susie_rss_lambda(z, R, n, lambda = 'estimate', L = 10) on the first 1000 columns of N3finemapping: wall seconds of one fit after one untimed fit, wall seconds of one eigendecomposition of R, and peak resident kB of the process" \
  "$(work niter=niter final_elbo=elbo)$sides"
