#!/usr/bin/env bash
# PR9e's perf probe: wall time and peak resident memory of
# susie_rss(z, R, n, R_finite = B, R_mismatch = "eb_mix", track_fit = TRUE,
# control = susie_rss_control(mixture_reference_p = 1e-6)) on the ld_mismatch region from the
# installed Python wheel and from the oracle, interleaved one round each at a time in the same
# amd64 container. The fit takes tens of milliseconds, so a round times 20 fits inside one
# process, after one untimed fit, and reports the mean of the 20: process start-up and imports
# are outside the clock. Fails when the two fits differ in iteration count or final objective,
# since the timings would then cover different work. Writes <report-dir>/perf-mismatch.json.
#
#   oracle/m3/perf-mismatch.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-mismatch.sh <report-dir> [rounds]" "${2:-7}" "$@"

perf_pair oracle/m3/perf-mismatch elbo /lanes-py/perf/mismatch
summarize oracle python
judge_pair
perf_write perf-mismatch "susie_rss(z, R, n, R_finite = B, R_mismatch = eb_mix, track_fit = TRUE, mixture_reference_p = 1e-6) on ld_mismatch: mean wall seconds of 20 fits after one untimed fit, and peak resident kB of the process" \
  "$(work niter=niter final_objective=elbo)$sides"
