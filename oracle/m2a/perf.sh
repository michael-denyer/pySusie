#!/usr/bin/env bash
# PR7's perf lane: wall time and peak memory of susie_ss(XtX, Xty, yty, n, refine = TRUE) on
# FinemappingConvergence1k, for the oracle, the Rust core and the installed Python wheel, in
# interleaved rounds inside the x86_64 container. The Rust core is also timed with a thread
# budget of 1, where the candidates of a refinement step run one after another, and without
# refinement at both budgets, so the gain from running candidates side by side can be told from
# the gain of the kernels' own threads.
#
#   oracle/m2a/perf.sh <report-dir> [rounds]
#
# Needs the wheel that oracle/python/lanes.sh <corpus> <report> build installs. Writes
# <report-dir>/perf-refine.json and exits non-zero when the Python median exceeds the oracle's.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
if [ $# -lt 1 ]; then
  echo "usage: oracle/m2a/perf.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-m2a/perf
case $rounds in
  '' | *[!0-9]* | 0) echo "rounds must be a positive integer, got '$rounds'" >&2; exit 2 ;;
esac
mkdir -p "$report_dir" || exit 1

SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" bench -p susie-core --bench refine --no-run >&2 || exit 1
docker exec -w /src "$container" Rscript --vanilla oracle/m2a/perf.R "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
rust() {
  docker exec -w /src -e CARGO_TARGET_DIR=/build/target -e SUSIE_REFINE_PERF="$dump" "$@" "$container" \
    cargo bench -p susie-core --bench refine
}
oracle=() rust=() serial=() python=() plain=() plain1=() opeak=() rpeak=() r1peak=() ppeak=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m2a/perf.R) || exit 1
  r=$(rust) || exit 1
  r1=$(rust -e SUSIE_REFINE_THREADS=1) || exit 1
  n=$(rust -e SUSIE_REFINE_OFF=1) || exit 1
  n1=$(rust -e SUSIE_REFINE_OFF=1 -e SUSIE_REFINE_THREADS=1) || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m2a/perf.py "$dump") || exit 1
  os=$(field oracle_seconds <<<"$o") rs=$(field rust_seconds <<<"$r") ps=$(field python_seconds <<<"$p")
  r1s=$(field rust_seconds <<<"$r1") ns=$(field rust_seconds <<<"$n") n1s=$(field rust_seconds <<<"$n1")
  [ -n "$os" ] && [ -n "$rs" ] && [ -n "$ps" ] && [ -n "$r1s" ] && [ -n "$ns" ] && [ -n "$n1s" ] \
    || { echo "round $i produced no timing (oracle '$os', rust '$rs', serial '$r1s', python '$ps', no refine '$ns' and '$n1s')" >&2; exit 1; }
  if ! perf_matches elbo oracle "$o" rust "$r" rust "$r1" python "$p"; then
    printf 'round %s: the fits differ\n%s\n%s\n%s\n%s\n' "$i" "$o" "$r" "$r1" "$p" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s, rust ${rs}s, rust at one thread ${r1s}s, python ${ps}s" >&2
  oracle+=("$os") rust+=("$rs") serial+=("$r1s") python+=("$ps")
  plain+=("$ns") plain1+=("$n1s")
  opeak+=("$(field oracle_peak_kb <<<"$o")") rpeak+=("$(field rust_peak_kb <<<"$r")")
  r1peak+=("$(field rust_peak_kb <<<"$r1")")
  ppeak+=("$(field python_peak_kb <<<"$p")")
done
threads=$(field rust_threads <<<"$r")

om=$(median "${oracle[@]}")
rm_=$(median "${rust[@]}")
sm=$(median "${serial[@]}")
pm=$(median "${python[@]}")
nm=$(median "${plain[@]}")
n1m=$(median "${plain1[@]}")
verdict=$(awk -v o="$om" -v p="$pm" 'BEGIN {print (p <= o) ? "pass" : "fail"}')
out=$report_dir/perf-refine.json
cat > "$out" <<EOF
{"metric": "susie_ss(XtX, Xty, yty, n, refine = TRUE) on FinemappingConvergence1k (p = 1001): wall seconds of one fit after one untimed fit, and peak resident kB of the process",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "niter": $(field oracle_niter <<<"$o"), "final_elbo": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")],
 "rust_seconds": [$(join "${rust[@]}")],
 "rust_one_thread_seconds": [$(join "${serial[@]}")],
 "python_seconds": [$(join "${python[@]}")],
 "rust_no_refine_seconds": [$(join "${plain[@]}")],
 "rust_no_refine_one_thread_seconds": [$(join "${plain1[@]}")],
 "oracle_median": $om, "rust_median": $rm_, "rust_one_thread_median": $sm, "python_median": $pm,
 "rust_no_refine_median": $nm, "rust_no_refine_one_thread_median": $n1m,
 "rust_thread_budget": $threads,
 "oracle_over_python": $(awk -v o="$om" -v p="$pm" 'BEGIN {printf "%.2f", o / p}'),
 "refine_speedup_from_threads": $(awk -v s="$sm" -v r="$rm_" 'BEGIN {printf "%.2f", s / r}'),
 "no_refine_speedup_from_threads": $(awk -v s="$n1m" -v r="$nm" 'BEGIN {printf "%.2f", s / r}'),
 "oracle_peak_kb": $(largest "${opeak[@]}"), "rust_peak_kb": $(largest "${rpeak[@]}"), "rust_one_thread_peak_kb": $(largest "${r1peak[@]}"), "python_peak_kb": $(largest "${ppeak[@]}"),
 "rule": "fail when the Python median exceeds the oracle median", "result": "$verdict"}
EOF
cat "$out"
[ "$verdict" = pass ]
