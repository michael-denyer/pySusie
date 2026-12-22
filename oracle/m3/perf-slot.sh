#!/usr/bin/env bash
# PR9d's perf probe: wall time and peak resident memory of
# susie(X, y, L = 10, slot_prior = slot_prior_betabinom()) on N3finemapping from
# the installed Python wheel and from the oracle, interleaved one round each at a time in the
# same amd64 container. Fails when the two fits differ in iteration count or final objective,
# since the timings would then cover different work. Writes <report-dir>/perf-slot.json.
#
#   oracle/m3/perf-slot.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-slot.sh <report-dir> [rounds]" "${2:-7}" "$@"

perf_pair oracle/m3/perf-slot elbo /lanes-py/perf/slot
summarize oracle python
judge_pair
perf_write perf-slot "susie(X, y, L = 10, slot_prior = slot_prior_betabinom()) on N3finemapping: $one_fit" \
  "$(work niter=niter final_objective=elbo)$sides"
