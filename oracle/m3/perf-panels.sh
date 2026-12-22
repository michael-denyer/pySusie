#!/usr/bin/env bash
# PR9j's perf probe: the rss_mismatch vignette's multi-panel call susie_rss(z = mp$z, R = mp$R,
# n = mp$n), the oracle (oracle/m3/perf-panels.R) and the installed wheel
# (oracle/m3/perf-panels.py) interleaved, each round a fresh process per side. Writes
# <report-dir>/perf-panels.json.
#
#   oracle/m3/perf-panels.sh <report-dir> [rounds]
#
# Rule: fail when the Python median exceeds the oracle median of the same run, or when the
# Python peak exceeds the oracle's. Under Rosetta the numbers are development numbers.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-panels.sh <report-dir> [rounds]" "${2:-7}" "$@"
dump=/lanes-py/perf/panels

oracle_r oracle/m3/perf-panels.R dump "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/m3/perf-panels.R fit) || exit 1
  p=$(wheel_py oracle/m3/perf-panels.py "$dump") || exit 1
  perf_round "round $i" panels oracle "$o" python "$p"
done
summarize oracle python
judge_pair
perf_write perf-panels \
  "susie_rss(z = mp\$z, R = mp\$R, n = mp\$n) on rss_mismatch_cases\$multi_panel: $one_fit" \
  "$(work niter=niter final_objective=elbo omega_1=omega)$sides"
