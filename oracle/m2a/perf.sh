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
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/m2a/perf.sh <report-dir> [rounds]" "${2:-7}" "$@"
dump=/lanes-m2a/perf
# rust <name> [docker exec options]...: times the Rust core, and prints its fields under the name.
rust() { rust_bench refine -e SUSIE_REFINE_PERF="$dump" "${@:2}" | sed "s/^rust_/$1_/"; }

rust_build bench -p susie-core --bench refine || exit 1
oracle_r oracle/m2a/perf.R "$dump" >&2 || exit 1
for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/m2a/perf.R) || exit 1
  r=$(rust rust) || exit 1
  r1=$(rust rust_one_thread -e SUSIE_REFINE_THREADS=1) || exit 1
  n=$(rust rust_no_refine -e SUSIE_REFINE_OFF=1) || exit 1
  n1=$(rust rust_no_refine_one_thread -e SUSIE_REFINE_OFF=1 -e SUSIE_REFINE_THREADS=1) || exit 1
  p=$(wheel_py oracle/m2a/perf.py "$dump") || exit 1
  perf_round "round $i" elbo oracle "$o" rust "$r" rust_one_thread "$r1" python "$p"
  keep rust_no_refine_seconds "$n"
  keep rust_no_refine_one_thread_seconds "$n1"
done

rust_one_thread_median='' rust_no_refine_median='' rust_no_refine_one_thread_median=''
summarize oracle rust rust_one_thread python rust_no_refine rust_no_refine_one_thread
judge "fail when the Python median exceeds the oracle median" 'python_median <= oracle_median'
perf_write perf-refine \
  "susie_ss(XtX, Xty, yty, n, refine = TRUE) on FinemappingConvergence1k (p = 1001): $one_fit" \
  "$(work niter=niter final_elbo=elbo)$sides
 \"rust_thread_budget\": $(field rust_threads <<<"$r"),
 \"oracle_over_python\": $(ratio 2 "$oracle_median" "$python_median"),
 \"refine_speedup_from_threads\": $(ratio 2 "$rust_one_thread_median" "$rust_median"),
 \"no_refine_speedup_from_threads\": $(ratio 2 "$rust_no_refine_one_thread_median" "$rust_no_refine_median"),"
