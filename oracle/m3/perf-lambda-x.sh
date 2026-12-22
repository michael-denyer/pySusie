#!/usr/bin/env bash
# PR9h's perf probe: wall time and peak resident memory of
# susie_rss_lambda(z, X = X, n = 574, L = 10, lambda = "estimate") on N3finemapping from the
# installed Python wheel and from the oracle, interleaved one round each at a time in the same
# amd64 container. A round times one fit after one untimed fit in its own process. Each round
# also times the svd step alone, svd(standardize_X(X), nu = 0), in R and through susie-core's
# svd (the release build of tests/svd_gate.rs). Fails when the two fits differ in iteration
# count or final objective, since the timings would then cover different work. Writes
# <report-dir>/perf-lambda-x.json.
#
#   oracle/m3/perf-lambda-x.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-lambda-x.sh <report-dir> [rounds]" "${2:-7}" "$@"
dump=/lanes-py/perf/lambda-x

oracle_r oracle/m3/perf-lambda-x.R "$dump" >&2 || exit 1
# Builds the svd timing test, then runs its binary directly in each round.
rust_build test -p susie-core --release --test svd_gate || exit 1
binary=$(docker exec "$container" sh -c 'ls -t /build/target/release/deps/svd_gate-* | grep -v "\.d$" | head -1') \
  || exit 1

for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/m3/perf-lambda-x.R) || exit 1
  p=$(wheel_py oracle/m3/perf-lambda-x.py "$dump") || exit 1
  s=$(docker exec -e SUSIE_SVD_TIMING_DIR="$dump" "$container" "$binary" --ignored --exact \
      svd_step_timing --nocapture 2>&1) || { echo "$s" >&2; exit 1; }
  perf_round "round $i" elbo oracle "$o" python "$p"
  keep oracle_svd_seconds "$o"
  keep rust_svd_seconds "$s"
done
summarize oracle python oracle_svd rust_svd
judge_pair
perf_write perf-lambda-x \
  "susie_rss_lambda(z, X = X, n = 574, L = 10, lambda = estimate) on N3finemapping: $one_fit" \
  "$(work niter=niter final_objective=elbo)\"svd_step\": \"svd(standardize_X(X), nu = 0), 574 by 1001, median of three calls per round\", $sides"
