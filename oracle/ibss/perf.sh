#!/usr/bin/env bash
# PR3's perf probe: wall time and peak resident memory of susie(X, y, L = 10), the oracle's fit
# and the port's interleaved one round each at a time in the same amd64 container. Fails when the
# two fits differ in iteration count or final ELBO, since the timings would then cover different
# work. Writes <report-dir>/perf-<dataset>.json.
#
#   oracle/ibss/perf.sh <report-dir> [N3finemapping|unmappable_data] [rounds]
#
# The dataset defaults to N3finemapping (574 by 1001) and rounds to 7. Under Rosetta both sides
# run emulated, x87 included: development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
if [ $# -lt 1 ]; then
  echo "usage: oracle/ibss/perf.sh <report-dir> [N3finemapping|unmappable_data] [rounds]" >&2
  exit 2
fi
report_dir=$1
dataset=${2:-N3finemapping}
rounds=${3:-7}
mkdir -p "$report_dir" || exit 1

SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" bench -p susie-core --bench ibss --no-run >&2 || exit 1
docker exec -w /src "$container" Rscript --vanilla oracle/ibss/perf.R "$dataset" /perf-ibss >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() rust=() opeak=() rpeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/ibss/perf.R "$dataset" 2>/dev/null) || exit 1
  r=$(docker exec -w /src -e CARGO_TARGET_DIR=/build/target -e SUSIE_IBSS_PERF=/perf-ibss "$container" \
        cargo bench -p susie-core --bench ibss 2>/dev/null) || exit 1
  os=$(field oracle_seconds <<<"$o") rs=$(field rust_seconds <<<"$r")
  [ -n "$os" ] && [ -n "$rs" ] || { echo "round $i produced no timing (oracle '$os', rust '$rs')" >&2; exit 1; }
  if ! perf_matches elbo oracle "$o" rust "$r"; then
    printf 'round %s: the fits differ\n%s\n%s\n' "$i" "$o" "$r" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s, rust ${rs}s" >&2
  oracle+=("$os") rust+=("$rs")
  opeak+=("$(field oracle_peak_kb <<<"$o")") rpeak+=("$(field rust_peak_kb <<<"$r")")
done

om=$(median "${oracle[@]}")
rm_=$(median "${rust[@]}")
op=$(largest "${opeak[@]}")
rp=$(largest "${rpeak[@]}")
verdict=$(awk -v o="$om" -v r="$rm_" -v op="$op" -v rp="$rp" 'BEGIN {print (r <= o && rp <= op) ? "pass" : "fail"}')
ratio=$(awk -v o="$om" -v r="$rm_" 'BEGIN {printf "%.1f", o / r}')
out=$report_dir/perf-$dataset.json
cat > "$out" <<EOF
{"metric": "susie(X, y, L = 10) on $dataset: wall seconds of one fit after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_elbo": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "rust_seconds": [$(join "${rust[@]}")],
 "oracle_median": $om, "rust_median": $rm_, "oracle_over_rust": $ratio,
 "oracle_peak_kb": $op, "rust_peak_kb": $rp,
 "rule": "fail when the Rust median exceeds the oracle median, or Rust's peak memory exceeds the oracle's", "result": "$verdict"}
EOF
cat "$out"
[ "$verdict" = pass ]
