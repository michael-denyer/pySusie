#!/usr/bin/env bash
# PR9l's perf probe: susie(X[, 1:300], y, L = 10, unmappable_effects = "ash", max_iter = 30) on
# unmappable_data, the oracle (oracle/m3/perf-ash.R) and the installed wheel
# (oracle/m3/perf-ash.py) interleaved, each round a fresh process per side. Writes
# <report-dir>/perf-ash.json.
#
#   oracle/m3/perf-ash.sh <report-dir> [rounds]
#
# Rule: fail when the Python median exceeds the oracle median of the same run, or when the
# Python peak exceeds the oracle's. Under Rosetta the numbers are development numbers.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-ash.sh <report-dir> [rounds]" "${2:-7}" "$@"
dump=/lanes-py/perf/ash

oracle_r oracle/m3/perf-ash.R dump "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/m3/perf-ash.R susie) || exit 1
  p=$(wheel_py oracle/m3/perf-ash.py susie "$dump") || exit 1
  perf_round "round $i" elbo oracle "$o" python "$p"
done
summarize oracle python
judge_pair
perf_write perf-ash \
  "susie(X[, 1:300], y, L = 10, unmappable_effects = ash, max_iter = 30) on unmappable_data: $one_fit" \
  "\"susie\": {$(work niter=niter final_objective=elbo)$sides\"result\": \"$verdict\"},"
