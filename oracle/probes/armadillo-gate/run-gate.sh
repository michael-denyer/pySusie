#!/usr/bin/env bash
# The Armadillo gate: can the port reproduce susieR's compiled caisa_cpp and
# mr_ash_rss_cpp bit for bit?
#
#   oracle/probes/armadillo-gate/run-gate.sh
#
# Runs in the test container, which is the oracle image with a Rust toolchain. It inspects
# susieR's shared library, measures whether its results move with the OpenMP thread count,
# rebuilds it under other compiler flags, generates the mrash-kernels slice and runs the
# port's kernels against it. Results land in oracle/probes/armadillo-gate/results/, and
# summary.txt there has one line per question. docs/gates/armadillo-gate.md reads them.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
here=oracle/probes/armadillo-gate
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
work=/armadillo-gate
results=$root/$here/results

# Starts the container if needed and copies the checkout to /src.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version >&2 || exit 1
in_src() { docker exec -w /src "$container" "$@"; }

in_src Rscript --vanilla oracle/manifest.R > /dev/null || { echo "the container is not the locked oracle" >&2; exit 1; }
in_src rm -rf "$work" || exit 1
in_src sh "$here/container-gate.sh" "$here" "$work/results" || exit 1
in_src Rscript --vanilla oracle/gen_corpus.R mrash-kernels >&2 || exit 1
in_src sh -c "mkdir -p $work/corpus && mv out/corpus/mrash-kernels $work/corpus/" || exit 1

mkdir -p "$results" || exit 1
docker exec "$container" tar -C "$work/results" -cf - . | tar -C "$results" -xf - || exit 1

SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" \
  --config "env.SUSIE_M3_CORPUS=\"$work/corpus\"" \
  --config 'env.SUSIE_M3_SLICES="mrash-kernels"' \
  test -p susie-core --release --test m3 -- --include-ignored --nocapture m3_corpus_matches_the_oracle \
  | tee /dev/stderr | grep '^mrash-kernels: ' > "$results/rust.txt"
rust=$?

# One line per question. A digest table has "<call>\t<output>\t<md5>" lines.
differing() { diff "$1" "$2" | grep -c '^<'; }
total=$(wc -l < "$results/threads-1.tsv" | tr -d ' ')
{
  grep -E '^(producer|fused_multiply_add_instructions|blas_lapack_imports|libm_imports|openmp_imports|processors) ' "$results/shared-library.txt"
  for t in 2 3 4 8; do
    echo "threads $t against 1: $(differing "$results/threads-1.tsv" "$results/threads-$t.tsv") of $total outputs differ"
  done
  echo "outputs that differ at any thread count:"
  for t in 2 3 4 8; do diff "$results/threads-1.tsv" "$results/threads-$t.tsv" | grep '^<' | cut -f1,2 | sed 's/^< /  /'; done | grep -v '^ *$' | sort -u
  if [ -f "$results/threads-unstable.txt" ]; then cat "$results/threads-unstable.txt"; else echo "10 more runs at 4 threads: all equal the first"; fi
  while read -r name fma flags; do
    echo "build $name ($flags; $fma fused multiply-adds; libm $(cat "$results/build-$name.libm")): $(differing "$results/threads-4.tsv" "$results/build-$name.tsv") of $total outputs differ from the installed library"
  done < "$results/builds.txt"
  cat "$results/rust.txt"
} > "$results/summary.txt"
cat "$results/summary.txt"
exit "$rust"
