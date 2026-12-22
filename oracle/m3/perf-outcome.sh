#!/usr/bin/env bash
# PR9f's perf probe: the oracle and the installed wheel, interleaved, `rounds` rounds of
# susie_post_outcome_configuration(list(t1, t2), method = "coloc_pairwise") on fits of the two
# N3finemapping traits. Each round times `reps` calls in one process on each side, so start-up and
# the fits do not count, and reports the seconds per call. Fails when the Python median exceeds
# the oracle median of the same run, or the Python peak memory the oracle's.
#
#   oracle/m3/perf-outcome.sh <report-dir> [rounds] [reps]
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m3/perf-outcome.sh <report-dir> [rounds] [reps]" "${2:-7}" "$@"
reps=${3:-200}
dump=/lanes-py/perf/outcome

oracle_r oracle/m3/perf-outcome.R dump "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/m3/perf-outcome.R round "$reps") || exit 1
  p=$(wheel_py oracle/m3/perf-outcome.py "$dump" "$reps") || exit 1
  perf_round "round $i" outcome oracle "$o" python "$p"
done
summarize oracle python
judge_pair
perf_write perf-outcome \
  'susie_post_outcome_configuration(list(t1, t2), method = \"coloc_pairwise\") on susie(X, Y[, k], L = 10) fits of the two N3finemapping traits: wall seconds per call over '"$reps"' calls in one process after one untimed call, and peak resident kB of the process' \
  "\"reps_per_round\": $reps, $(work rows=rows sum_pp_h4=h4)$sides"
