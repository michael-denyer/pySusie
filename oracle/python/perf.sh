#!/usr/bin/env bash
# PR6's perf probe: wall time and peak resident memory of susie_rss(z, R, n, L = 10) from the
# installed Python wheel, the Rust core's bench and the oracle, interleaved one round each at a
# time in the same amd64 container. Fails when the three fits differ in iteration count or
# final ELBO, since the timings would then cover different work. Writes
# <report-dir>/perf-<dataset>.json.
#
#   oracle/python/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]
#
# Run oracle/python/wheel.sh first. The dataset defaults to N3finemapping (p = 1001) and rounds
# to 7; sim5000 is a seeded p = 5000 simulation whose LD matrix is 191 MiB. Under Rosetta every
# side runs emulated, x87 included: development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
if [ $# -lt 1 ]; then
  echo "usage: oracle/python/perf.sh <report-dir> [N3finemapping|sim5000] [rounds]" >&2
  exit 2
fi
report_dir=$1
dataset=${2:-N3finemapping}
rounds=${3:-7}
dump=/lanes-py/perf/$dataset
mkdir -p "$report_dir" || exit 1

SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" bench -p susie-core --bench sumstats --no-run >&2 || exit 1
docker exec -w /src "$container" Rscript --vanilla oracle/sumstats/perf.R "$dataset" "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
oracle=() rust=() python=() opeak=() rpeak=() ppeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/sumstats/perf.R "$dataset") || exit 1
  r=$(docker exec -w /src -e CARGO_TARGET_DIR=/build/target -e SUSIE_SUMSTATS_PERF="$dump" "$container" \
        cargo bench -p susie-core --bench sumstats) || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/python/perf.py "$dump") || exit 1
  os=$(field oracle_seconds <<<"$o") rs=$(field rust_seconds <<<"$r") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$rs" ] && [ -n "$ps" ] \
    || { echo "round $i produced no timing (oracle '$os', rust '$rs', python '$ps')" >&2; exit 1; }
  if ! perf_matches elbo oracle "$o" rust "$r" python "$p"; then
    printf 'round %s: the fits differ\n%s\n%s\n%s\n' "$i" "$o" "$r" "$p" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s, rust ${rs}s, python ${ps}s" >&2
  oracle+=("$os") rust+=("$rs") python+=("$ps")
  opeak+=("$(field oracle_peak_kb <<<"$o")") rpeak+=("$(field rust_peak_kb <<<"$r")")
  ppeak+=("$(field python_peak_kb <<<"$p")")
done
ld_kb=$(docker exec "$container" du -k "$dump/R.f64" | awk '{print $1}')

om=$(median "${oracle[@]}")
rm_=$(median "${rust[@]}")
pm=$(median "${python[@]}")
pp=$(largest "${ppeak[@]}")
overhead=$(awk -v p="$pm" -v r="$rm_" 'BEGIN {printf "%.1f", 100 * (p / r - 1)}')
verdict=$(awk -v o="$om" -v r="$rm_" -v p="$pm" -v ld="$ld_kb" -v pp="$pp" \
  'BEGIN {print (p <= 1.05 * r && p <= o && pp <= 2 * ld + 153600) ? "pass" : "fail"}')
out=$report_dir/perf-$dataset.json
cat > "$out" <<EOF
{"metric": "susie_rss(z, R, n, L = 10) on $dataset: wall seconds of one fit after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_elbo": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "rust_seconds": [$(join "${rust[@]}")],
 "python_seconds": [$(join "${python[@]}")],
 "oracle_median": $om, "rust_median": $rm_, "python_median": $pm,
 "python_overhead_percent": $overhead,
 "oracle_peak_kb": $(largest "${opeak[@]}"), "rust_peak_kb": $(largest "${rpeak[@]}"), "python_peak_kb": $pp,
 "ld_matrix_kb": $ld_kb,
 "rule": "fail when the Python median exceeds the Rust median by more than 5%, or exceeds the oracle median, or Python's peak memory exceeds twice the LD matrix plus 150 MB; OpenBLAS R and numpy on MKL are not measured", "result": "$verdict"}
EOF
cat "$out"
[ "$verdict" = pass ]
