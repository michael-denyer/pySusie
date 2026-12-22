#!/usr/bin/env bash
# PR3's perf probe: wall time and peak resident memory of susie(X, y, L = 10), the oracle's fit
# and the port's interleaved one round each at a time in the same amd64 container. Fails when the
# two fits differ in iteration count or final ELBO, since the timings would then cover different
# work. Writes <report-dir>/perf-<dataset>.json.
#
#   oracle/ibss/perf.sh <report-dir> [N3finemapping|unmappable_data] [rounds]
#
# The dataset defaults to N3finemapping (574 by 1001) and rounds to 7. Under Rosetta both sides
# run emulated, x87 included: development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/ibss/perf.sh <report-dir> [N3finemapping|unmappable_data] [rounds]" "${3:-7}" "$@"
dataset=${2:-N3finemapping}

rust_build bench -p susie-core --bench ibss || exit 1
oracle_r oracle/ibss/perf.R "$dataset" /perf-ibss >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/ibss/perf.R "$dataset" 2>/dev/null) || exit 1
  r=$(rust_bench ibss -e SUSIE_IBSS_PERF=/perf-ibss 2>/dev/null) || exit 1
  perf_round "round $i" elbo oracle "$o" rust "$r"
done
summarize oracle rust
judge "fail when the Rust median exceeds the oracle median, or Rust's peak memory exceeds the oracle's" \
  'rust_median <= oracle_median && rust_peak <= oracle_peak'
perf_write "perf-$dataset" "susie(X, y, L = 10) on $dataset: $one_fit" \
  "$(work niter=niter final_elbo=elbo)$sides\"oracle_over_rust\": $(ratio 1 "$oracle_median" "$rust_median"),"
