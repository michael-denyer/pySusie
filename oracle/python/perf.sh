#!/usr/bin/env bash
# PR6's perf probe: wall time and peak resident memory of susie_rss(z, R, n, L = 10) from the
# installed Python wheel, the Rust core's bench and the oracle, interleaved one round each at a
# time in the same amd64 container. Fails when the three fits differ in iteration count or
# final ELBO, since the timings would then cover different work. Writes
# <report-dir>/perf-<dataset>.json.
#
#   oracle/python/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]
#
# Run oracle/python/wheel.sh first. The dataset defaults to N3finemapping (p = 1001) and rounds
# to 7; sim5000 is a seeded p = 5000 simulation whose LD matrix is 191 MiB. Under Rosetta every
# side runs emulated, x87 included: development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/python/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]" "${3:-7}" "$@"
dataset=${2:-N3finemapping}
dump=/lanes-py/perf/$dataset

rust_build bench -p susie-core --bench sumstats || exit 1
oracle_r oracle/sumstats/perf.R "$dataset" "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/sumstats/perf.R "$dataset") || exit 1
  r=$(rust_bench sumstats -e SUSIE_SUMSTATS_PERF="$dump") || exit 1
  p=$(wheel_py oracle/python/perf.py "$dump") || exit 1
  perf_round "round $i" elbo oracle "$o" rust "$r" python "$p"
done
ld_kb=$(docker exec "$container" du -k "$dump/R.f64" | awk '{print $1}')

summarize oracle rust python
overhead=$(awk -v p="$python_median" -v r="$rust_median" 'BEGIN {printf "%.1f", 100 * (p / r - 1)}')
judge "fail when the Python median exceeds the Rust median by more than 5%, or exceeds the oracle median, or Python's peak memory exceeds twice the LD matrix plus 150 MB; OpenBLAS R and numpy on MKL are not measured" \
  'python_median <= 1.05 * rust_median && python_median <= oracle_median && python_peak <= 2 * ld_kb + 153600' \
  -v ld_kb="$ld_kb"
perf_write "perf-$dataset" "susie_rss(z, R, n, L = 10) on $dataset: $one_fit" \
  "$(work niter=niter final_elbo=elbo)$sides\"python_overhead_percent\": $overhead, \"ld_matrix_kb\": $ld_kb,"
