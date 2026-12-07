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
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-outcome.sh <report-dir> [rounds] [reps]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
reps=${3:-200}
dump=/lanes-py/perf/outcome
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-outcome.R dump "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"

oracle=() python=() opeak=() ppeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-outcome.R round "$reps") || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m3/perf-outcome.py "$dump" "$reps") || exit 1
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$ps" ] \
    || { echo "round $i produced no timing (oracle '$os', python '$ps')" >&2; exit 1; }
  if ! perf_matches outcome oracle "$o" python "$p"; then
    printf 'round %s: the tables differ\n%s\n%s\n' "$i" "$o" "$p" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s, python ${ps}s per call" >&2
  oracle+=("$os") python+=("$ps")
  opeak+=("$(field oracle_peak_kb <<<"$o")") ppeak+=("$(field python_peak_kb <<<"$p")")
done
om=$(median "${oracle[@]}") pm=$(median "${python[@]}")
opk=$(largest "${opeak[@]}") ppk=$(largest "${ppeak[@]}")
verdict=$(awk -v o="$om" -v p="$pm" -v ok="$opk" -v pk="$ppk" \
  'BEGIN {print (p <= o && pk <= ok) ? "pass" : "fail"}')

out=$report_dir/perf-outcome.json
cat > "$out" <<JSON
{"metric": "susie_post_outcome_configuration(list(t1, t2), method = \"coloc_pairwise\") on susie(X, Y[, k], L = 10) fits of the two N3finemapping traits: wall seconds per call over $reps calls in one process after one untimed call, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds, "reps_per_round": $reps,
 "rows": $(field oracle_rows <<<"$o"), "sum_pp_h4": $(field oracle_h4 <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")], "python_seconds": [$(join "${python[@]}")],
 "oracle_median": $om, "python_median": $pm, "oracle_peak_kb": $opk, "python_peak_kb": $ppk,
 "rule": "fail when the Python median exceeds the oracle median or the Python peak exceeds the oracle peak", "result": "$verdict"}
JSON
cat "$out"
[ "$verdict" = pass ]
