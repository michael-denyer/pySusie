#!/usr/bin/env bash
# PR8's perf probe: wall time and peak resident memory of
# susie_rss_lambda(z, R, n, lambda = "estimate", L = 10) at p = 1000 from the installed Python
# wheel and from the oracle, and of the eigendecomposition of R alone, interleaved one round
# each at a time in the same amd64 container. Fails when the two fits differ in iteration count
# or final ELBO, since the timings would then cover different work. Writes
# <report-dir>/perf-rss-lambda.json.
#
#   oracle/m2b/perf.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
if [ $# -lt 1 ]; then
  echo "usage: oracle/m2b/perf.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-py/perf/rss-lambda
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m2b/perf.R "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() python=() oeigen=() peigen=() opeak=() ppeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m2b/perf.R) || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m2b/perf.py "$dump") || exit 1
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$ps" ] \
    || { echo "round $i produced no timing (oracle '$os', python '$ps')" >&2; exit 1; }
  if ! perf_matches elbo oracle "$o" python "$p"; then
    printf 'round %s: the fits differ\n%s\n%s\n' "$i" "$o" "$p" >&2
    exit 1
  fi
  oe=$(field oracle_eigen_seconds <<<"$o") pe=$(field python_eigen_seconds <<<"$p")
  echo "round $i: fit oracle ${os}s, python ${ps}s; eigen oracle ${oe}s, python ${pe}s" >&2
  oracle+=("$os") python+=("$ps") oeigen+=("$oe") peigen+=("$pe")
  opeak+=("$(field oracle_peak_kb <<<"$o")") ppeak+=("$(field python_peak_kb <<<"$p")")
done

om=$(median "${oracle[@]}")
pm=$(median "${python[@]}")
verdict=$(awk -v o="$om" -v p="$pm" 'BEGIN {print (p <= 2 * o) ? "pass" : "fail"}')
out=$report_dir/perf-rss-lambda.json
cat > "$out" <<JSON
{"metric": "susie_rss_lambda(z, R, n, lambda = 'estimate', L = 10) on the first 1000 columns of N3finemapping: wall seconds of one fit after one untimed fit, wall seconds of one eigendecomposition of R, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_elbo": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "python_seconds": [$(join "${python[@]}")],
 "oracle_eigen_seconds": [$(join "${oeigen[@]}")],
 "python_eigen_seconds": [$(join "${peigen[@]}")],
 "oracle_median": $om, "python_median": $pm,
 "oracle_eigen_median": $(median "${oeigen[@]}"), "python_eigen_median": $(median "${peigen[@]}"),
 "oracle_peak_kb": $(largest "${opeak[@]}"), "python_peak_kb": $(largest "${ppeak[@]}"),
 "rule": "fail when the Python median of the fit exceeds twice the oracle median", "result": "$verdict"}
JSON
cat "$out"
[ "$verdict" = pass ]
