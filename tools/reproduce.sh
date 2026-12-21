#!/usr/bin/env bash
# Rebuild the oracle image, check it against oracle/oracle.lock, rerun the kernel probe, regenerate
# the committed fixture, and regenerate the corpus (`m1`, `m2a`, `m2b`, `m3`) against
# oracle/corpus.lock.
# Exits non-zero on oracle drift, a probe mismatch, a fixture that differs from what is committed,
# or a corpus file whose SHA-256 differs from oracle/corpus.lock. docs/corpus.md describes the corpus.
# SUSIE_REPRODUCE_OUT names the scratch directory when callers need the fresh corpus for lanes;
# by default a temporary directory is created. The corpus is in <scratch>/corpus/corpus. A named
# directory must be empty or absent, so no case from an earlier run reaches the lanes.
# SUSIE_CORPUS_JOBS (default 1) is how many corpus slices generate at once. They share one
# container, so raise SUSIE_ORACLE_MEMORY with it.
#
# On x86_64 Linux the probe runs natively. Elsewhere it is cross-built for x86_64-unknown-linux-musl
# and runs inside the oracle container, which on Apple Silicon means Rosetta: useful for
# development, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/.." && pwd) || exit 1
image=${SUSIE_ORACLE_IMAGE:-susie-oracle:dev}
work=${SUSIE_REPRODUCE_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/susie-reproduce.XXXXXX")} || exit 1
if [ -n "${SUSIE_REPRODUCE_OUT:-}" ] && [ -n "$(ls -A "$work" 2>/dev/null)" ]; then
  echo "SUSIE_REPRODUCE_OUT=$work is not empty" >&2
  exit 1
fi
mkdir -p "$work" || exit 1
probe_manifest="$root/oracle/probes/x87blas/Cargo.toml"

echo "== oracle image" >&2
image_before=$(docker image inspect --format '{{.Id}}' "$image" 2>/dev/null)
docker build --platform linux/amd64 -t "$image" "$root/oracle" >&2 || exit 1
image_after=$(docker image inspect --format '{{.Id}}' "$image") || exit 1
echo "$image is $image_after (before the build: ${image_before:-absent})" >&2

echo "== oracle lock" >&2
SUSIE_ORACLE_OUT="$work/manifest" "$root/oracle/run.sh" oracle/manifest.R || exit

echo "== probe data from the oracle" >&2
SUSIE_ORACLE_OUT="$work" "$root/oracle/run.sh" oracle/probes/gen_probe.R || exit

echo "== kernel probe" >&2
if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ]; then
  cargo build --release --manifest-path "$probe_manifest" >&2 || exit 1
  "$root/oracle/probes/x87blas/target/release/x87blas-probe" "$work/probe/data.txt" || exit 1
else
  RUSTFLAGS="-C linker=rust-lld -C linker-flavor=ld.lld -C target-feature=+crt-static" \
    cargo build --release --target x86_64-unknown-linux-musl --manifest-path "$probe_manifest" >&2 || exit 1
  mkdir -p "$work/run"
  cp "$root/oracle/probes/x87blas/target/x86_64-unknown-linux-musl/release/x87blas-probe" "$work/run/probe"
  cp "$work/probe/data.txt" "$work/run/data.txt"
  COPYFILE_DISABLE=1 tar -C "$work/run" -cf - probe data.txt \
    | docker run --rm -i --platform linux/amd64 --memory "${SUSIE_ORACLE_MEMORY:-1500m}" "$image" \
      sh -c 'cd /work && tar -xf - 2>/dev/null && ./probe data.txt' \
    || exit
fi

echo "== committed fixture" >&2
SUSIE_ORACLE_OUT="$work/fixture" "$root/oracle/run.sh" oracle/fixtures/make_example.R || exit
if ! diff -r "$root/tests/fixtures/golden/example-rss" "$work/fixture/golden/example-rss" >&2; then
  echo "FAIL tests/fixtures/golden/example-rss differs from a fresh oracle run" >&2
  exit 1
fi

echo "== corpus (m1, m2a, m2b, m3)" >&2
SUSIE_ORACLE_OUT="$work/corpus" "$root/oracle/run.sh" oracle/gen_corpus.R \
  --jobs "${SUSIE_CORPUS_JOBS:-1}" m1 m2a m2b m3 || exit
# Comment lines carry the image ID and CPU features, which vary by host, so they are not compared.
# The per-slice locks name the files that differ.
corpus_ok=1
diff <(grep -v '^#' "$root/oracle/corpus.lock") <(grep -v '^#' "$work/corpus/corpus.lock") >&2 || corpus_ok=0
diff -r "$root/oracle/corpus-lock" "$work/corpus/corpus-lock" >&2 || corpus_ok=0
if [ "$corpus_ok" -ne 1 ]; then
  echo "FAIL the regenerated corpus differs from oracle/corpus.lock and oracle/corpus-lock/" >&2
  exit 1
fi
column -t "$work/corpus/corpus-timing.tsv" >&2
echo "PASS oracle lock, probe, fixture and corpus reproduce; corpus in $work/corpus/corpus" >&2
