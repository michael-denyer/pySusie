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
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-sparse.sh <report-dir> [rounds] [design] [dense-rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
design=${3:-vignette}
dense_rounds=${4:-0}
dump=/lanes-py/perf/sparse-$design
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-sparse.R "$design" "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() python=() opeak=() ppeak=() dense=() dpeak=()
for ((i = 1; i <= rounds; i++)); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-sparse.R "$design") || exit 1
  p=$(docker exec -w /tmp -e PYTHONPATH=/src/tools/parity_py "$container" \
        /lanes-py/venv/bin/python /src/oracle/m3/perf-sparse.py "$dump" sparse) || exit 1
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$ps" ] \
    || { echo "round $i produced no timing (oracle '$os', python '$ps')" >&2; exit 1; }
  if ! perf_matches elbo oracle "$o" python "$p"; then
    printf 'round %s: the fits differ\n%s\n%s\n' "$i" "$o" "$p" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s $(field oracle_peak_kb <<<"$o") kB, python ${ps}s $(field python_peak_kb <<<"$p") kB" >&2
  oracle+=("$os") python+=("$ps")
  opeak+=("$(field oracle_peak_kb <<<"$o")") ppeak+=("$(field python_peak_kb <<<"$p")")
done
for ((i = 1; i <= dense_rounds; i++)); do
  d=$(docker exec -w /tmp -e PYTHONPATH=/src/tools/parity_py "$container" \
        /lanes-py/venv/bin/python /src/oracle/m3/perf-sparse.py "$dump" dense) || exit 1
  echo "dense round $i: python $(field python_seconds <<<"$d")s $(field python_peak_kb <<<"$d") kB" >&2
  dense+=("$(field python_seconds <<<"$d")") dpeak+=("$(field python_peak_kb <<<"$d")")
done

om=$(median "${oracle[@]}")
pm=$(median "${python[@]}")
opk=$(largest "${opeak[@]}")
ppk=$(largest "${ppeak[@]}")
dense_json=null
if [ "$dense_rounds" -gt 0 ]; then
  dense_json="{\"seconds\": [$(join "${dense[@]}")], \"median\": $(median "${dense[@]}"), \"peak_kb\": $(largest "${dpeak[@]}")}"
fi
verdict=$(awk -v o="$om" -v p="$pm" -v ok="$opk" -v pk="$ppk" \
  'BEGIN {print (p <= o && pk <= ok) ? "pass" : "fail"}')
out=$report_dir/perf-sparse-$design.json
cat > "$out" <<JSON
{"metric": "susie(X, y) on the $design design of oracle/m3/perf-sparse.R, X a dgCMatrix and a CSC matrix: wall seconds of one fit after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_objective": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "python_seconds": [$(join "${python[@]}")],
 "oracle_median": $om, "python_median": $pm,
 "oracle_peak_kb": $opk, "python_peak_kb": $ppk,
 "python_dense_route": $dense_json,
 "rule": "fail when the Python median exceeds the oracle median or the Python peak exceeds the oracle peak", "result": "$verdict"}
JSON
cat "$out"
[ "$verdict" = pass ]
