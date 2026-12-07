#!/usr/bin/env bash
# PR4's perf probe: wall time and peak resident memory of susie_rss(z, R, n, L = 10), the oracle's
# fit and the port's interleaved one round each at a time in the same amd64 container, and the
# port's count of products with the LD matrix, computed and reused. Fails when the two fits differ
# in iteration count or final ELBO, since the timings would then cover different work. Writes
# <report-dir>/perf-<dataset>.json.
#
#   oracle/sumstats/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]
#
# The dataset defaults to N3finemapping (p = 1001) and rounds to 7; sim5000 is a seeded p = 5000
# simulation whose LD matrix is 191 MiB. Under Rosetta both sides run emulated, x87 included:
# development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
if [ $# -lt 1 ]; then
  echo "usage: oracle/sumstats/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]" >&2
  exit 2
fi
report_dir=$1
dataset=${2:-N3finemapping}
rounds=${3:-7}
mkdir -p "$report_dir" || exit 1

SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" bench -p susie-core --bench sumstats --no-run >&2 || exit 1
docker exec -w /src "$container" Rscript --vanilla oracle/sumstats/perf.R "$dataset" /perf-sumstats >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() rust=() opeak=() rpeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/sumstats/perf.R "$dataset" 2>/dev/null) || exit 1
  r=$(docker exec -w /src -e CARGO_TARGET_DIR=/build/target -e SUSIE_SUMSTATS_PERF=/perf-sumstats "$container" \
        cargo bench -p susie-core --bench sumstats 2>/dev/null) || exit 1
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
computed=$(field rust_products_computed <<<"$r")
reused=$(field rust_products_reused <<<"$r")
ld_kb=$(docker exec "$container" du -k /perf-sumstats/R.f64 | awk '{print $1}')

om=$(median "${oracle[@]}")
rm_=$(median "${rust[@]}")
op=$(largest "${opeak[@]}")
rp=$(largest "${rpeak[@]}")
verdict=$(awk -v o="$om" -v r="$rm_" -v ld="$ld_kb" -v rp="$rp" 'BEGIN {print (r <= o && rp <= 2 * ld + 102400) ? "pass" : "fail"}')
ratio=$(awk -v o="$om" -v r="$rm_" 'BEGIN {printf "%.1f", o / r}')
out=$report_dir/perf-$dataset.json
cat > "$out" <<EOF
{"metric": "susie_rss(z, R, n, L = 10) on $dataset: wall seconds of one fit after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_elbo": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "rust_seconds": [$(join "${rust[@]}")],
 "oracle_median": $om, "rust_median": $rm_, "oracle_over_rust": $ratio,
 "oracle_peak_kb": $op, "rust_peak_kb": $rp, "ld_matrix_kb": $ld_kb,
 "ld_products_computed": $computed, "ld_products_reused": $reused, "ld_products_in_r": $((computed + reused)),
 "rule": "fail when the Rust median exceeds the oracle median, or Rust's peak memory exceeds twice the LD matrix plus 100 MB; the OpenBLAS median is not measured", "result": "$verdict"}
EOF
cat "$out"
[ "$verdict" = pass ]
