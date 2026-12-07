#!/usr/bin/env bash
# Runs the PR8 eigen gate end to end and copies its result tables into results/.
#
#   oracle/probes/eigen-gate/run-gate.sh
#
# Everything runs in the container of oracle/kernels/test-linux.sh, whose image is the oracle
# with a Rust toolchain and gfortran:
# 1. oracle/manifest.R must pass, so the R that writes the dumps is the locked oracle.
# 2. gen.R builds the matrix set and dumps each matrix with the bits of R's eigen().
# 3. container-gate.sh compiles crates/susie-lapack/fortran under each flag set and compares.
# 4. The Rust test eigen_gate reads the same dumps through susie-core's eigen_symmetric.
# The dumps (about 260 MB) stay in the container under /eigen-gate; only tables are committed.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
here=oracle/probes/eigen-gate
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
dumps=/eigen-gate

# Starts the container if needed and copies the checkout to /src.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version >&2 || exit 1
in_src() { docker exec -w /src "$container" "$@"; }

in_src Rscript --vanilla oracle/manifest.R > /dev/null || { echo "the container is not the locked oracle" >&2; exit 1; }
if [ "${EIGEN_GATE_SKIP_GEN:-0}" != 1 ]; then
  in_src rm -rf "$dumps" || exit 1
  in_src Rscript --vanilla "$here/gen.R" "$dumps" >&2 || exit 1
fi
in_src sh "$here/container-gate.sh" crates/susie-lapack "$dumps"
gate=$?

mkdir -p "$root/$here/results"
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" \
  --config "env.SUSIE_EIGEN_GATE_DIR=\"$dumps\"" \
  test -p susie-core --release --test eigen_gate -- --ignored --nocapture \
  | tee /dev/stderr | grep '^eigen gate, Rust' > "$root/$here/results/rust.txt"
rust=$?

for f in manifest.tsv gen.log flags.txt fma.txt summary.txt; do
  docker cp "$container:$dumps/$f" "$root/$here/results/$f" || exit 1
done
for tag in A B Blto V O0 O3v3 O2fma; do
  docker cp "$container:$dumps/result_$tag.tsv" "$root/$here/results/result_$tag.tsv" || exit 1
done
cat "$root/$here/results/summary.txt" "$root/$here/results/rust.txt"
[ "$gate" -eq 0 ] && [ "$rust" -eq 0 ]
