#!/usr/bin/env bash
# Runs the PR9j kernel gate end to end and copies its result tables into results/.
#
#   oracle/probes/potrf-gate/run-gate.sh
#
# Everything runs in the container of oracle/kernels/test-linux.sh, whose image is the oracle
# with a Rust toolchain and gfortran:
# 1. oracle/manifest.R must pass, so the R that writes the dumps is the locked oracle.
# 2. gen.R builds the inputs and dumps each with the bits of R's chol(), chol2inv(),
#    backsolve(), cov2cor() and susieR's safe_cov2cor().
# 3. The eigen gate's container-gate.sh compiles crates/susie-lapack/fortran under each flag
#    set, links this directory's probe.c, and compares chol, chol2inv and backsolve.
#    POTRF_GATE_SKIP_C=1 skips this step.
# 4. The Rust test potrf_gate reads the same dumps through susie-core's chol, chol2inv,
#    backsolve_cols, cov2cor and safe_cov2cor, the first two over the vendored LAPACK.
# The dumps (about 150 MB) stay in the container under /potrf-gate; only tables are committed.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
here=oracle/probes/potrf-gate
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
dumps=/potrf-gate

# Refreshes /src with this checkout, so the container runs the files committed here.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version > /dev/null || exit 1
in_src() { docker exec -w /src "$@"; }
in_src "$container" Rscript --vanilla oracle/manifest.R > /dev/null || { echo "the container is not the locked oracle" >&2; exit 1; }
if [ "${POTRF_GATE_SKIP_GEN:-0}" != 1 ]; then
  in_src "$container" rm -rf "$dumps" || exit 1
  # The trace() chatter and susieR's hints are filtered out; R's errors and warnings are not.
  in_src "$container" Rscript --vanilla "$here/gen.R" "$dumps" 2>&1 | grep -v '^Tracing\|^Untracing\|^\[1\]\|^HINT' >&2 || exit 1
fi
gate=0
if [ "${POTRF_GATE_SKIP_C:-0}" != 1 ]; then
  in_src -e GATE_PROBE="/src/$here/probe.c" -e EIGEN_GATE_BUILD=/tmp/potrf-gate-build "$container" \
    sh oracle/probes/eigen-gate/container-gate.sh crates/susie-lapack "$dumps" > /dev/null
  gate=$?
fi

mkdir -p "$root/$here/results"
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" \
  --config "env.SUSIE_POTRF_GATE_DIR=\"$dumps\"" \
  test -p susie-core --release --test potrf_gate -- --ignored --exact potrf_gate_dumps_match_bit_for_bit --nocapture \
  | tee /dev/stderr | grep -E '^(chol|chol2inv|backsolve|cov2cor) gate' > "$root/$here/results/rust.txt"
rust=$?

for k in chol chol2inv backsolve cov2cor; do
  for f in "$k.tsv" "result_rust_$k.tsv"; do
    docker cp "$container:$dumps/$f" "$root/$here/results/$f" || exit 1
  done
done
docker cp "$container:$dumps/gen.log" "$root/$here/results/gen.log" || exit 1
if [ "${POTRF_GATE_SKIP_C:-0}" != 1 ]; then
  for f in flags.txt fma.txt summary.txt; do
    docker cp "$container:$dumps/$f" "$root/$here/results/$f" || exit 1
  done
  for tag in A B Blto V O0 O3v3 O2fma; do
    for k in chol chol2inv backsolve; do
      docker cp "$container:$dumps/result_${k}_$tag.tsv" "$root/$here/results/result_${k}_$tag.tsv" || exit 1
    done
  done
  cat "$root/$here/results/summary.txt"
  # The unblocked control must match every factor up to order 64 and miss one above it, or the
  # set cannot tell the blocked route from the unblocked one.
  awk '/^V: control, unblocked dpotrf2/ { if ($8 == $10 && $16 < $18) ok = 1 } END { exit !ok }' \
    "$root/$here/results/summary.txt" || { echo "gate: the unblocked control does not separate the routes" >&2; gate=1; }
fi
cat "$root/$here/results/rust.txt"
[ "$gate" -eq 0 ] && [ "$rust" -eq 0 ]
