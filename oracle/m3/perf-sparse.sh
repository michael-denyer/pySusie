#!/usr/bin/env bash
# PR9g's perf probe: wall time and peak resident memory of susie(X, y) on a sparse X from the
# installed Python wheel and from the oracle, interleaved one round each at a time in the same
# amd64 container, on a design that oracle/m3/perf-sparse.R names. Fails when the two fits
# differ in iteration count or final objective, since the timings would then cover different
# work. With <dense-rounds> above 0 it also times the port's dense route, the same matrix as a
# dense array, for its peak memory; that fit is its own target and is not compared.
# Writes <report-dir>/perf-sparse-<design>.json.
#
#   oracle/m3/perf-sparse.sh <report-dir> [rounds] [design] [dense-rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7, the design to vignette, dense rounds
# to 0. Under Rosetta both sides run emulated: development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-sparse.sh <report-dir> [rounds] [design] [dense-rounds]" "${2:-7}" "$@"
design=${3:-vignette}
dense_rounds=${4:-0}
dump=/lanes-py/perf/sparse-$design
# wheel <route>, sparse or dense
wheel() {
  docker exec -w /tmp -e PYTHONPATH=/src/tools/parity_py "$container" \
    /lanes-py/venv/bin/python /src/oracle/m3/perf-sparse.py "$dump" "$1"
}

oracle_r oracle/m3/perf-sparse.R "$design" "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/m3/perf-sparse.R "$design") || exit 1
  p=$(wheel sparse) || exit 1
  perf_round "round $i" elbo oracle "$o" python "$p"
done
dense_python_seconds='' dense_python_peak_kb='' dense=null
# `seq 1 0` counts down on macOS.
for ((i = 1; i <= dense_rounds; i++)); do
  d=$(wheel dense) || exit 1
  store=dense_ keep python_seconds "$d"
  store=dense_ keep python_peak_kb "$d"
  echo "dense round $i: python $(field python_seconds <<<"$d")s $(field python_peak_kb <<<"$d") kB" >&2
done
if [ "$dense_rounds" -gt 0 ]; then
  # shellcheck disable=SC2086  # the kept values are words.
  dense="{\"seconds\": [$(join $dense_python_seconds)], \"median\": $(median $dense_python_seconds), \"peak_kb\": $(largest $dense_python_peak_kb)}"
fi
summarize oracle python
judge_pair
perf_write "perf-sparse-$design" \
  "susie(X, y) on the $design design of oracle/m3/perf-sparse.R, X a dgCMatrix and a CSC matrix: $one_fit" \
  "$(work niter final_objective=elbo)$sides\"python_dense_route\": $dense,"
