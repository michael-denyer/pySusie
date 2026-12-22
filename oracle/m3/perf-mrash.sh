#!/usr/bin/env bash
# PR9k's perf probe: wall time and peak resident memory of mr.ash(X, y) and of mr.ash.rss at
# tol = 1e-4 on N3finemapping, from the installed Python wheel and from the oracle, interleaved
# one round of each side at a time in the same amd64 container. Fails when the two sides of a
# fit differ in iteration count or last objective, since the timings would then cover different
# work. Writes <report-dir>/perf-mrash.json.
#
#   oracle/m3/perf-mrash.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-mrash.sh <report-dir> [rounds]" "${2:-7}" "$@"
dump=/lanes-py/perf/mrash

oracle_r oracle/m3/perf-mrash.R dump "$dump" >&2 || exit 1
fits=() overall=pass
for fit in mr.ash mr.ash.rss; do
  store=${fit//./_}_
  for i in $(seq 1 "$rounds"); do
    o=$(oracle_r oracle/m3/perf-mrash.R "$fit") || exit 1
    p=$(wheel_py oracle/m3/perf-mrash.py "$fit" "$dump") || exit 1
    perf_round "$fit round $i" objective oracle "$o" python "$p"
  done
  summarize oracle python
  judge_pair
  [ "$verdict" = pass ] || overall=fail
  fits+=("{\"fit\": \"$fit\", $(work niter=niter final_objective=objective)$sides\"result\": \"$verdict\"}")
done
verdict=$overall
rule='fail when either Python median exceeds its oracle median or either Python peak exceeds its oracle peak'
perf_write perf-mrash \
  "mr.ash(X, y) and mr.ash.rss(bhat, shat, cor(X), var(y), n, s0, w0, tol = 1e-4, max_iter = 1000) on N3finemapping: $one_fit" \
  "\"fits\": [$(join "${fits[@]}")],"
