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
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-mrash.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-py/perf/mrash
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-mrash.R dump "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"

entries=()
verdict=pass
for which in mr.ash mr.ash.rss; do
  oracle=() python=() opeak=() ppeak=()
  for i in $(seq 1 "$rounds"); do
    o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-mrash.R "$which") || exit 1
    p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m3/perf-mrash.py "$which" "$dump") || exit 1
    os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
    [ -n "$os" ] && [ -n "$ps" ] \
      || { echo "$which round $i produced no timing (oracle '$os', python '$ps')" >&2; exit 1; }
    if ! perf_matches objective oracle "$o" python "$p"; then
      printf '%s round %s: the fits differ\n%s\n%s\n' "$which" "$i" "$o" "$p" >&2
      exit 1
    fi
    echo "$which round $i: oracle ${os}s, python ${ps}s" >&2
    oracle+=("$os") python+=("$ps")
    opeak+=("$(field oracle_peak_kb <<<"$o")") ppeak+=("$(field python_peak_kb <<<"$p")")
  done
  om=$(median "${oracle[@]}") pm=$(median "${python[@]}")
  opk=$(largest "${opeak[@]}") ppk=$(largest "${ppeak[@]}")
  result=$(awk -v o="$om" -v p="$pm" -v ok="$opk" -v pk="$ppk" \
    'BEGIN {print (p <= o && pk <= ok) ? "pass" : "fail"}')
  [ "$result" = pass ] || verdict=fail
  entries+=("{\"fit\": \"$which\", \"niter\": $(field oracle_niter <<<"$o"), \"final_objective\": $(field oracle_objective <<<"$o"),
  \"oracle_seconds\": [$(join "${oracle[@]}")], \"python_seconds\": [$(join "${python[@]}")],
  \"oracle_median\": $om, \"python_median\": $pm, \"oracle_peak_kb\": $opk, \"python_peak_kb\": $ppk, \"result\": \"$result\"}")
done

out=$report_dir/perf-mrash.json
cat > "$out" <<JSON
{"metric": "mr.ash(X, y) and mr.ash.rss(bhat, shat, cor(X), var(y), n, s0, w0, tol = 1e-4, max_iter = 1000) on N3finemapping: wall seconds of one fit after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "fits": [$(join "${entries[@]}")],
 "rule": "fail when either Python median exceeds its oracle median or either Python peak exceeds its oracle peak", "result": "$verdict"}
JSON
cat "$out"
[ "$verdict" = pass ]
