#!/usr/bin/env bash
# Run the Linux kernel, constructor, SER, post-processing and LAPACK dump tests with fresh
# inputs. test-linux.sh creates a clean source tree in the oracle's Rust container.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export SUSIE_RS_CONTAINER=${SUSIE_RS_CONTAINER:-susie-rs-generated-$(basename "$root")}
# The data_small RSS case alone uses a 7,430 by 7,430 correlation matrix and its R temporaries.
export SUSIE_RS_MEMORY=${SUSIE_RS_MEMORY:-5g}
src=${SUSIE_RS_SRC:-/src}
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version

run=(docker exec -w "$src" -e "CARGO_TARGET_DIR=${SUSIE_RS_TARGET:-/build/target}"
  -e "SUSIE_KERNEL_CORPUS=$src/out" -e "SUSIE_CTOR_CORPUS=$src/out" -e "SUSIE_POST_CORPUS=$src/out"
  -e "SUSIE_EIGEN_GATE_DIR=$src/out/eigen-gate" -e "SUSIE_SVD_GATE_DIR=$src/out/svd-gate"
  -e "SUSIE_POTRF_GATE_DIR=$src/out/potrf-gate" -e "SUSIE_CHOL_SOLVE_GATE_DIR=$src/out/chol-solve-gate"
  "$SUSIE_RS_CONTAINER")
test_count() {
  local count=$1
  shift
  python3 "$root/tools/require-tests.py" "$count" "${run[@]}" cargo test -p susie-core --locked --release "$@"
}

"${run[@]}" Rscript --vanilla oracle/manifest.R
"${run[@]}" Rscript --vanilla oracle/kernels/gen_kernels.R full
for target in blas brent dnorm reduce rng x87; do
  test_count 1 --test "$target" -- --ignored oracle_corpus
done
"${run[@]}" Rscript --vanilla oracle/constructors/gen.R full
test_count 1 --test data_ctor -- --ignored --exact data_ctor_corpus_matches_the_oracle
"${run[@]}" Rscript --vanilla oracle/ser/gen_ser.R full
"${run[@]}" mkdir -p corpus
"${run[@]}" ln -s "$src/out" corpus/ser
test_count 1 --test ser -- --ignored --exact ser_corpus
"${run[@]}" Rscript --vanilla oracle/post/gen_post.R full
test_count 5 --test post -- --ignored oracle_corpus

for gate in eigen svd potrf chol-solve; do
  "${run[@]}" Rscript --vanilla "oracle/probes/$gate-gate/gen.R" "out/$gate-gate"
  target=${gate//-/_}_gate
  test_count 1 --test "$target" -- --ignored --exact "${target}_dumps_match_bit_for_bit"
done
