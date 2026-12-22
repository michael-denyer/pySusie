#!/usr/bin/env bash
# PR9a's perf probe: wall time and peak resident memory of
# susie(X, y, L = 10, estimate_residual_method = "NIG") on N3finemapping from the installed
# Python wheel and from the oracle, interleaved one round each at a time in the same amd64
# container. Fails when the two fits differ in iteration count or final objective, since the
# timings would then cover different work. Writes <report-dir>/perf-nig.json.
#
#   oracle/m3/perf.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf.sh <report-dir> [rounds]" "${2:-7}" "$@"

perf_pair oracle/m3/perf elbo /lanes-py/perf/nig
summarize oracle python
judge_pair
perf_write perf-nig "susie(X, y, L = 10, estimate_residual_method = 'NIG') on N3finemapping: $one_fit" \
  "$(work niter=niter final_objective=elbo)$sides"
