#!/usr/bin/env bash
# PR9b's perf probe: wall time and peak resident memory of
# susie_get_posterior_samples(fit, 1000) after set.seed(1), on a fit of N3finemapping with
# L = 10, from the installed Python wheel and from the oracle, interleaved one round each at a
# time in the same amd64 container. Fails when the two sides differ in the number of non-zero
# draws or in the largest one, since the timings would then cover different work. Writes
# <report-dir>/perf-samples.json.
#
#   oracle/m3/perf-samples.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-samples.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-py/perf/samples
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-samples.R "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() python=() opeak=() ppeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-samples.R) || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m3/perf-samples.py "$dump") || exit 1
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$ps" ] \
    || { echo "round $i produced no timing (oracle '$os', python '$ps')" >&2; exit 1; }
  if ! perf_matches samples oracle "$o" python "$p"; then
    printf 'round %s: the draws differ\n%s\n%s\n' "$i" "$o" "$p" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s, python ${ps}s" >&2
  oracle+=("$os") python+=("$ps")
  opeak+=("$(field oracle_peak_kb <<<"$o")") ppeak+=("$(field python_peak_kb <<<"$p")")
done

om=$(median "${oracle[@]}")
pm=$(median "${python[@]}")
opk=$(largest "${opeak[@]}")
ppk=$(largest "${ppeak[@]}")
verdict=$(awk -v o="$om" -v p="$pm" 'BEGIN {print (p <= o) ? "pass" : "fail"}')
out=$report_dir/perf-samples.json
cat > "$out" <<JSON
{"metric": "susie_get_posterior_samples(fit, 1000) after set.seed(1), on a fit of N3finemapping with L = 10: wall seconds of one call after one untimed call, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "nonzero": $(field oracle_nonzero <<<"$o"), "largest": $(field oracle_largest <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "python_seconds": [$(join "${python[@]}")],
 "oracle_median": $om, "python_median": $pm,
 "oracle_peak_kb": $opk, "python_peak_kb": $ppk,
 "rule": "fail when the Python median exceeds the oracle median", "result": "$verdict"}
JSON
cat "$out"
[ "$verdict" = pass ]
