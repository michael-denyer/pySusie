#!/usr/bin/env bash
# Runs the PR9i kernel gate end to end and copies its result tables into results/.
#
#   oracle/probes/chol-solve-gate/run-gate.sh
#
# Everything runs in the container of oracle/kernels/test-linux.sh, whose image is the oracle
# with a Rust toolchain and gfortran:
# 1. oracle/manifest.R must pass, so the R that writes the dumps is the locked oracle.
# 2. gen.R builds the inputs and dumps each with the bits of R's chol(pivot = TRUE), solve() and
#    matrixStats::logSumExp().
# 3. The eigen gate's container-gate.sh compiles crates/susie-lapack/fortran under each flag
#    set, links this directory's probe.c, and compares chol and solve. CHOL_SOLVE_GATE_SKIP_C=1
#    skips this step.
# 4. The Rust test chol_solve_gate reads the same dumps through susie-core's chol_pivot, solve
#    and log_sum_exp, the first two over the vendored LAPACK of susie-lapack.
# The dumps (about 60 MB) stay in the container under /chol-solve-gate; only tables are committed.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
here=oracle/probes/chol-solve-gate
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
dumps=/chol-solve-gate

# Starts the container if needed and copies the checkout to /src.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version >&2 || exit 1
in_src() { docker exec -w /src "$@"; }

in_src "$container" Rscript --vanilla oracle/manifest.R > /dev/null || { echo "the container is not the locked oracle" >&2; exit 1; }
if [ "${CHOL_SOLVE_GATE_SKIP_GEN:-0}" != 1 ]; then
  in_src "$container" rm -rf "$dumps" || exit 1
  # The trace() chatter and susieR's hints are filtered out; R's errors and warnings are not.
  in_src "$container" Rscript --vanilla "$here/gen.R" "$dumps" 2>&1 | grep -v '^Tracing\|^Untracing\|^\[1\]\|^HINT' >&2 || exit 1
fi
gate=0
if [ "${CHOL_SOLVE_GATE_SKIP_C:-0}" != 1 ]; then
  in_src -e GATE_PROBE="/src/$here/probe.c" -e EIGEN_GATE_BUILD=/tmp/chol-solve-gate-build "$container" \
    sh oracle/probes/eigen-gate/container-gate.sh crates/susie-lapack "$dumps" > /dev/null
  gate=$?
fi

mkdir -p "$root/$here/results"
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" \
  --config "env.SUSIE_CHOL_SOLVE_GATE_DIR=\"$dumps\"" \
  test -p susie-core --release --test chol_solve_gate -- --ignored --exact chol_solve_gate_dumps_match_bit_for_bit --nocapture \
  | tee /dev/stderr | grep -E '^(chol|solve|logSumExp) (gate|control)' > "$root/$here/results/rust.txt"
rust=$?

for f in chol.tsv solve.tsv lse.tsv gen.log result_rust_chol.tsv result_rust_solve.tsv result_rust_lse.tsv; do
  docker cp "$container:$dumps/$f" "$root/$here/results/$f" || exit 1
done
if [ "${CHOL_SOLVE_GATE_SKIP_C:-0}" != 1 ]; then
  for f in flags.txt fma.txt summary.txt; do
    docker cp "$container:$dumps/$f" "$root/$here/results/$f" || exit 1
  done
  for tag in A B Blto V O0 O3v3 O2fma; do
    for k in chol solve; do
      docker cp "$container:$dumps/result_${k}_$tag.tsv" "$root/$here/results/result_${k}_$tag.tsv" || exit 1
    done
  done
  cat "$root/$here/results/summary.txt"
fi
cat "$root/$here/results/rust.txt"
[ "$gate" -eq 0 ] && [ "$rust" -eq 0 ]
