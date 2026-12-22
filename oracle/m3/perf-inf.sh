#!/usr/bin/env bash
# PR9i's perf probe: susie and susie_ss with unmappable_effects = "inf" on N3finemapping, the
# oracle (oracle/m3/perf-inf.R) and the installed wheel (oracle/m3/perf-inf.py) interleaved,
# each round a fresh process per side and call. Writes <report-dir>/perf-inf.json.
#
#   oracle/m3/perf-inf.sh <report-dir> [rounds]
#
# Rule: fail when either Python median exceeds its oracle median of the same run, or when a
# Python peak exceeds the oracle's. Under Rosetta the numbers are development numbers.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-inf.sh <report-dir> [rounds]" "${2:-7}" "$@"
dump=/lanes-py/perf/inf

oracle_r oracle/m3/perf-inf.R dump "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  for call in susie susie_ss; do
    o=$(oracle_r oracle/m3/perf-inf.R "$call") || exit 1
    p=$(wheel_py oracle/m3/perf-inf.py "$call" "$dump") || exit 1
    store=${call}_ perf_round "round $i $call" elbo oracle "$o" python "$p"
  done
done

calls='' overall=pass
for call in susie susie_ss; do
  store=${call}_
  summarize oracle python
  judge_pair
  [ "$verdict" = pass ] || overall=fail
  calls+="\"$call\": {$(work niter=niter final_objective=elbo)$sides\"result\": \"$verdict\"}, "
done
verdict=$overall
rule='fail when a Python median exceeds its oracle median or a Python peak exceeds the oracle peak'
perf_write perf-inf \
  "susie(X, y, L = 10, unmappable_effects = inf) and susie_ss(XtX, Xty, yty, n, L = 10, unmappable_effects = inf) on N3finemapping: $one_fit" \
  "$calls"
