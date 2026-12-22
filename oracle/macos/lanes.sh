#!/usr/bin/env bash
# PR10's lanes on macOS arm64, natively: the Rust corpus tests and the installed wheel's parity
# harness against a corpus the macOS oracle generated (oracle/macos/run.sh oracle/gen_corpus.R).
#
#   oracle/macos/lanes.sh <corpus-dir> <venv> <report-dir> [step ...]
#
# <corpus-dir> holds one directory per slice, as out/corpus does; <venv> is what
# oracle/macos/wheel.sh --parity made. Steps default to all of rust-m1 rust-m2a rust-m2b rust-m3 python
# control; optional generated-corpus and Python steps are rust-ctor ($SUSIE_CTOR_CORPUS), rust-ser
# (<repo>/corpus/ser), rust-kernels ($SUSIE_KERNEL_CORPUS), rust-post ($SUSIE_POST_CORPUS),
# vignette, layouts, loci and links.
# Each step's output goes to <report-dir>/<step>.log. oracle/macos/build-env.sh sets the build
# environment, as for wheel.sh.
set -u
set -o pipefail

if [ $# -lt 3 ]; then
  echo "usage: oracle/macos/lanes.sh <corpus-dir> <venv> <report-dir> [step ...]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
corpus=$1
venv=$2
report=$3
export PYTHONPATH="$root/tools/parity_py"
shift 3
[ $# -eq 0 ] && set -- rust-m1 rust-m2a rust-m2b rust-m3 python control
mkdir -p "$report/rust" || exit 1

# shellcheck disable=SC1091 # build-env.sh is checked on its own
. "$root/oracle/macos/build-env.sh" || exit 1
export SUSIE_IBSS_REPORT=$report/rust

# compared <slice>: whether the lanes compare the slice. They leave out the slices that hold only
# refusals: the *-gaps slices, as on Linux, and mr.ash and SuSiE-ash, which macOS refuses
# (crates/susie-core/tests/armadillo_refusal.rs and python/tests/test_armadillo_refusal.py test
# those refusals).
compared() {
  case $1 in *-gaps | mrash | mrash-* | ash | ash-*) return 1 ;; esac
}

# Every slice of the committed layout, so a corpus that lacks one fails the step that reads it.
# shellcheck source=oracle/lib/slices.sh
. "$root/oracle/lib/slices.sh"
slices=()
for group in m1 m2a m2b m3; do
  line=$(group_slices "$group") || exit 1
  read -ra names <<< "$line"
  for name in "${names[@]}"; do
    compared "$name" && slices+=("$name")
  done
done

# Each target must execute its own named corpus test. Cargo accepts a filter matching zero.
cargo_test() {
  (cd "$root" && python3 tools/require-tests.py 1 cargo test -p susie-core --locked --release \
    --test "$1" -- --ignored --exact --nocapture "$2")
}

status=0
for step in "$@"; do
  echo "== $step" >&2
  case $step in
    rust-m1)
      (
        export SUSIE_IND_CORPUS=$corpus SUSIE_SUMSTATS_CORPUS=$corpus
        export SUSIE_UNI_CORPUS=$corpus/univariate SUSIE_UNI_REPORT=$report/rust
        rc=0
        cargo_test ibss ibss_corpus_matches_the_oracle || rc=1
        cargo_test sumstats sumstats_corpus_matches_the_oracle || rc=1
        cargo_test univariate univariate_corpus_matches_the_oracle || rc=1
        exit "$rc"
      ) > "$report/$step.log" 2>&1 || status=1
      ;;
    rust-ctor)
      cargo_test data_ctor data_ctor_corpus_matches_the_oracle > "$report/$step.log" 2>&1 \
        || status=1
      ;;
    rust-ser)
      cargo_test ser ser_corpus > "$report/$step.log" 2>&1 || status=1
      ;;
    rust-kernels)
      (
        rc=0
        cargo_test blas blas_products_match_oracle_corpus || rc=1
        cargo_test brent brent_matches_oracle_corpus || rc=1
        cargo_test dnorm dnorm_matches_oracle_corpus || rc=1
        cargo_test reduce reductions_match_oracle_corpus || rc=1
        cargo_test rng rng_matches_oracle_corpus || rc=1
        exit "$rc"
      ) > "$report/$step.log" 2>&1 || status=1
      ;;
    rust-post)
      (cd "$root" && python3 tools/require-tests.py 5 cargo test -p susie-core --locked --release \
        --test post -- --ignored --nocapture oracle_corpus) > "$report/$step.log" 2>&1 || status=1
      ;;
    rust-m2a)
      SUSIE_M2A_CORPUS=$corpus cargo_test m2a m2a_corpus_matches_the_oracle \
        > "$report/$step.log" 2>&1 || status=1
      ;;
    rust-m2b)
      SUSIE_M2B_CORPUS=$corpus cargo_test m2b m2b_corpus_matches_the_oracle \
        > "$report/$step.log" 2>&1 || status=1
      ;;
    rust-m3)
      SUSIE_M3_CORPUS=$corpus cargo_test m3 m3_corpus_matches_the_oracle \
        > "$report/$step.log" 2>&1 || status=1
      ;;
    python)
      rm -f "$report/python.json" || exit 1
      args=()
      for s in "${slices[@]}"; do args+=(--corpus "$corpus/$s"); done
      (cd /tmp && "$venv/bin/python" -m susie_parity "${args[@]}" --report "$report/python.json") \
        > "$report/$step.log" 2>&1 || status=1
      ;;
    vignette)
      (
        rm -rf "$report/vignette-corpus" "$report/vignette-finemapping.json" \
          "$report/vignette-rss.json" "$report/sparse-suff-stat.json" || exit 1
        SUSIE_ORACLE_OUT="$report/vignette-corpus" "$root/oracle/macos/run.sh" oracle/python/gen.R || exit 1
        rc=0
        for v in vignette-finemapping vignette-rss sparse-suff-stat; do
          (cd /tmp && "$venv/bin/python" -m susie_parity \
            --corpus "$report/vignette-corpus/python/$v" \
            --ignore-message-prefix 'iter ' --ignore-message-prefix ' ' \
            --report "$report/$v.json") || rc=1
        done
        exit "$rc"
      ) > "$report/$step.log" 2>&1 || status=1
      ;;
    layouts | loci)
      (
        rm -f "$report/$step.json" || exit 1
        sim=$report/sim5000-ready
        if [ ! -d "$sim" ]; then
          stage=$(mktemp -d "$report/sim5000.XXXXXX") || exit 1
          (cd "$root" && "$root/oracle/macos/rref.sh" -f oracle/sumstats/perf.R --args sim5000 "$stage") || exit 1
          mv "$stage" "$sim" || exit 1
        fi
        (cd /tmp && "$venv/bin/python" "$root/oracle/python/$step.py" --perf-dir "$sim" \
          "$corpus" "$report")
      ) > "$report/$step.log" 2>&1 || status=1
      ;;
    links)
      (
        so=$(find "$venv" -name '_core*.so') || exit 1
        bash "$root/tools/wheel/check-links.sh" "$so"
      ) > "$report/$step.log" 2>&1 || status=1
      ;;
    control)
      # Some slices have no output Python can flip. The producer accepts those explicitly, but
      # still requires a caught flip overall and no unexpected case. Any execution error fails.
      # control.py also clears its report, but an import failure stops it before it can.
      rm -f "$report/control.json" || exit 1
      (cd /tmp && "$venv/bin/python" "$root/oracle/m2b/control.py" --allow-empty-slices \
        "$corpus" "$report/control.json" "${slices[@]}") \
        > "$report/$step.log" 2>&1 || status=1
      ;;
    *)
      echo "unknown step $step" >&2
      exit 2
      ;;
  esac
  grep -E 'cases match|cases, |SER calls|^test |flipped bit|match the oracle|bit-identical to serial|undefined symbols' "$report/$step.log" >&2 || true
done
exit "$status"
