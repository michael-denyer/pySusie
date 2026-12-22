#!/usr/bin/env bash
# PR4's perf probe: wall time and peak resident memory of susie_rss(z, R, n, L = 10), the oracle's
# fit and the port's interleaved one round each at a time in the same amd64 container, and the
# port's count of products with the LD matrix, computed and reused. Fails when the two fits differ
# in iteration count or final ELBO, since the timings would then cover different work. Writes
# <report-dir>/perf-<dataset>.json.
#
#   oracle/sumstats/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]
#
# The dataset defaults to N3finemapping (p = 1001) and rounds to 7; sim5000 is a seeded p = 5000
# simulation whose LD matrix is 191 MiB. Under Rosetta both sides run emulated, x87 included:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/sumstats/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]" "${3:-7}" "$@"
dataset=${2:-N3finemapping}

rust_build bench -p susie-core --bench sumstats || exit 1
oracle_r oracle/sumstats/perf.R "$dataset" /perf-sumstats >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/sumstats/perf.R "$dataset" 2>/dev/null) || exit 1
  r=$(rust_bench sumstats -e SUSIE_SUMSTATS_PERF=/perf-sumstats 2>/dev/null) || exit 1
  perf_round "round $i" elbo oracle "$o" rust "$r"
done
computed=$(field rust_products_computed <<<"$r")
reused=$(field rust_products_reused <<<"$r")
ld_kb=$(docker exec "$container" du -k /perf-sumstats/R.f64 | awk '{print $1}')

summarize oracle rust
judge "fail when the Rust median exceeds the oracle median, or Rust's peak memory exceeds twice the LD matrix plus 100 MB; the OpenBLAS median is not measured" \
  'rust_median <= oracle_median && rust_peak <= 2 * ld_kb + 102400' -v ld_kb="$ld_kb"
perf_write "perf-$dataset" "susie_rss(z, R, n, L = 10) on $dataset: $one_fit" \
  "$(work niter=niter final_elbo=elbo)$sides
 \"oracle_over_rust\": $(ratio 1 "$oracle_median" "$rust_median"), \"ld_matrix_kb\": $ld_kb,
 \"ld_products_computed\": $computed, \"ld_products_reused\": $reused, \"ld_products_in_r\": $((computed + reused)),"
