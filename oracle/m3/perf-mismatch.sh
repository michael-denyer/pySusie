#!/usr/bin/env bash
# PR9e's perf probe: wall time and peak resident memory of
# susie_rss(z, R, n, R_finite = B, R_mismatch = "eb_mix", track_fit = TRUE,
# control = susie_rss_control(mixture_reference_p = 1e-6)) on the ld_mismatch region from the
# installed Python wheel and from the oracle, interleaved one round each at a time in the same
# amd64 container. The fit takes tens of milliseconds, so a round times 20 fits inside one
# process, after one untimed fit, and reports the mean of the 20: process start-up and imports
# are outside the clock. Fails when the two fits differ in iteration count or final objective,
# since the timings would then cover different work. Writes <report-dir>/perf-mismatch.json.
#
#   oracle/m3/perf-mismatch.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-mismatch.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-py/perf/mismatch
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-mismatch.R "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() python=() opeak=() ppeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-mismatch.R) || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m3/perf-mismatch.py "$dump") || exit 1
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$ps" ] \
    || { echo "round $i produced no timing (oracle '$os', python '$ps')" >&2; exit 1; }
  if ! perf_matches elbo oracle "$o" python "$p"; then
    printf 'round %s: the fits differ\n%s\n%s\n' "$i" "$o" "$p" >&2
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
verdict=$(awk -v o="$om" -v p="$pm" -v ok="$opk" -v pk="$ppk" \
  'BEGIN {print (p <= o && pk <= ok) ? "pass" : "fail"}')
out=$report_dir/perf-mismatch.json
cat > "$out" <<JSON
{"metric": "susie_rss(z, R, n, R_finite = B, R_mismatch = eb_mix, track_fit = TRUE, mixture_reference_p = 1e-6) on ld_mismatch: mean wall seconds of 20 fits after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_objective": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "python_seconds": [$(join "${python[@]}")],
 "oracle_median": $om, "python_median": $pm,
 "oracle_peak_kb": $opk, "python_peak_kb": $ppk,
 "rule": "fail when the Python median exceeds the oracle median or the Python peak exceeds the oracle peak", "result": "$verdict"}
JSON
cat "$out"
[ "$verdict" = pass ]
