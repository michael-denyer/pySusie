#!/usr/bin/env bash
# Runs the PR9 svd gate end to end and copies its result tables into results/.
#
#   oracle/probes/svd-gate/run-gate.sh
#
# Everything runs in the container of oracle/kernels/test-linux.sh, whose image is the oracle
# with a Rust toolchain and gfortran:
# 1. oracle/manifest.R must pass, so the R that writes the dumps is the locked oracle.
# 2. gen.R builds the matrix set and dumps each matrix with the bits of R's La.svd().
# 3. The eigen gate's container-gate.sh compiles crates/susie-lapack/fortran under each flag
#    set, links this directory's probe.c, and compares. SVD_GATE_SKIP_C=1 skips this step.
# 4. The Rust test svd_gate reads the same dumps through susie-core's svd, which calls the
#    vendored dgesdd through susie-lapack, and writes result_rust.tsv.
# The dumps (about 400 MB) stay in the container under /svd-gate; only tables are committed.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
here=oracle/probes/svd-gate
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
dumps=/svd-gate

# Starts the container if needed and copies the checkout to /src.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version >&2 || exit 1
in_src() { docker exec -w /src "$@"; }

in_src "$container" Rscript --vanilla oracle/manifest.R > /dev/null || { echo "the container is not the locked oracle" >&2; exit 1; }
if [ "${SVD_GATE_SKIP_GEN:-0}" != 1 ]; then
  in_src "$container" rm -rf "$dumps" || exit 1
  in_src "$container" Rscript --vanilla "$here/gen.R" "$dumps" >&2 || exit 1
fi
gate=0
if [ "${SVD_GATE_SKIP_C:-0}" != 1 ]; then
  in_src -e GATE_PROBE="/src/$here/probe.c" -e EIGEN_GATE_BUILD=/tmp/svd-gate-build "$container" \
    sh oracle/probes/eigen-gate/container-gate.sh crates/susie-lapack "$dumps"
  gate=$?
fi

mkdir -p "$root/$here/results"
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" \
  --config "env.SUSIE_SVD_GATE_DIR=\"$dumps\"" \
  test -p susie-core --release --test svd_gate -- --ignored --exact svd_gate_dumps_match_bit_for_bit --nocapture \
  | tee /dev/stderr | grep '^svd gate, Rust' > "$root/$here/results/rust.txt"
rust=$?

for f in manifest.tsv gen.log result_rust.tsv; do
  docker cp "$container:$dumps/$f" "$root/$here/results/$f" || exit 1
done
if [ "${SVD_GATE_SKIP_C:-0}" != 1 ]; then
  for f in flags.txt fma.txt summary.txt; do
    docker cp "$container:$dumps/$f" "$root/$here/results/$f" || exit 1
  done
  for tag in A B Blto V O0 O3v3 O2fma; do
    docker cp "$container:$dumps/result_$tag.tsv" "$root/$here/results/result_$tag.tsv" || exit 1
  done
  cat "$root/$here/results/summary.txt"
fi
cat "$root/$here/results/rust.txt"
[ "$gate" -eq 0 ] && [ "$rust" -eq 0 ]
