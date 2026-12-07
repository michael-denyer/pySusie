#!/usr/bin/env bash
# PR9h's perf probe: wall time and peak resident memory of
# susie_rss_lambda(z, X = X, n = 574, L = 10, lambda = "estimate") on N3finemapping from the
# installed Python wheel and from the oracle, interleaved one round each at a time in the same
# amd64 container. A round times one fit after one untimed fit in its own process. Each round
# also times the svd step alone, svd(standardize_X(X), nu = 0), in R and through susie-core's
# svd (the release build of tests/svd_gate.rs). Fails when the two fits differ in iteration
# count or final objective, since the timings would then cover different work. Writes
# <report-dir>/perf-lambda-x.json.
#
#   oracle/m3/perf-lambda-x.sh <report-dir> [rounds]
#
# Run oracle/python/wheel.sh first. Rounds default to 7. Under Rosetta both sides run emulated:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-lambda-x.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-py/perf/lambda-x
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-lambda-x.R "$dump" || exit 1
# Builds the svd timing test, then runs its binary directly in each round.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" test -p susie-core --release \
  --test svd_gate --no-run >&2 || exit 1
binary=$(docker exec "$container" sh -c 'ls -t /build/target/release/deps/svd_gate-* | grep -v "\.d$" | head -1') \
  || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() python=() opeak=() ppeak=() osvd=() rsvd=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-lambda-x.R) || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m3/perf-lambda-x.py "$dump") || exit 1
  s=$(docker exec -e SUSIE_SVD_TIMING_DIR="$dump" "$container" "$binary" --ignored --exact \
      svd_step_timing --nocapture 2>&1) || { echo "$s" >&2; exit 1; }
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  ov=$(field oracle_svd_seconds <<<"$o") rv=$(field rust_svd_seconds <<<"$s")
  [ -n "$os" ] && [ -n "$ps" ] && [ -n "$ov" ] && [ -n "$rv" ] \
    || { echo "round $i produced no timing (oracle '$os', python '$ps', svd '$ov' '$rv')" >&2; exit 1; }
  if ! perf_matches elbo oracle "$o" python "$p"; then
    printf 'round %s: the fits differ\n%s\n%s\n' "$i" "$o" "$p" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s, python ${ps}s; svd oracle ${ov}s, rust ${rv}s" >&2
  oracle+=("$os") python+=("$ps") osvd+=("$ov") rsvd+=("$rv")
  opeak+=("$(field oracle_peak_kb <<<"$o")") ppeak+=("$(field python_peak_kb <<<"$p")")
done

om=$(median "${oracle[@]}")
pm=$(median "${python[@]}")
ovm=$(median "${osvd[@]}")
rvm=$(median "${rsvd[@]}")
opk=$(largest "${opeak[@]}")
ppk=$(largest "${ppeak[@]}")
verdict=$(awk -v o="$om" -v p="$pm" -v ok="$opk" -v pk="$ppk" \
  'BEGIN {print (p <= o && pk <= ok) ? "pass" : "fail"}')
out=$report_dir/perf-lambda-x.json
cat > "$out" <<JSON
{"metric": "susie_rss_lambda(z, X = X, n = 574, L = 10, lambda = estimate) on N3finemapping: wall seconds of one fit after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_objective": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "python_seconds": [$(join "${python[@]}")],
 "oracle_median": $om, "python_median": $pm,
 "oracle_peak_kb": $opk, "python_peak_kb": $ppk,
 "svd_step": "svd(standardize_X(X), nu = 0), 574 by 1001, median of three calls per round",
 "oracle_svd_seconds": [$(join "${osvd[@]}")],
 "rust_svd_seconds": [$(join "${rsvd[@]}")],
 "oracle_svd_median": $ovm, "rust_svd_median": $rvm,
 "rule": "fail when the Python median exceeds the oracle median or the Python peak exceeds the oracle peak", "result": "$verdict"}
JSON
cat "$out"
[ "$verdict" = pass ]
