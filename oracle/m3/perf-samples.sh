#!/usr/bin/env bash
# PR9b's perf probe: wall time and peak resident memory of
# susie_get_posterior_samples(fit, 1000) after set.seed(1), on a fit of N3finemapping with
# L = 10, from the installed Python wheel and from the oracle, interleaved one round each at a
# time in the same amd64 container. Fails when the two sides differ in the number of non-zero
# draws or in the largest one, since the timings would then cover different work. Writes
# <report-dir>/perf-samples.json.
#
#   oracle/m3/perf-samples.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-samples.sh <report-dir> [rounds]" "${2:-7}" "$@"

perf_pair oracle/m3/perf-samples samples /lanes-py/perf/samples
summarize oracle python
judge "fail when the Python median exceeds the oracle median" 'python_median <= oracle_median'
perf_write perf-samples "susie_get_posterior_samples(fit, 1000) after set.seed(1), on a fit of N3finemapping with L = 10: wall seconds of one call after one untimed call, and peak resident kB of the process" \
  "$(work nonzero=nonzero largest=largest)$sides"
