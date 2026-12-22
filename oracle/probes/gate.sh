# shellcheck shell=bash
# The steps of the LAPACK gates' run-gate.sh: eigen, svd, potrf and chol-solve. A gate's script
# sets `root`, sources this file and calls gate_start, gate_c, gate_rust, gate_copy, gate_copy_c
# and gate_finish. <GATE>_GATE_SKIP_GEN=1 keeps the dumps of the last run, and <GATE>_GATE_SKIP_C=1
# skips the C probe, as in CHOL_SOLVE_GATE_SKIP_C=1.

: "${root:?set root to the checkout first}"

in_src() { docker exec -w /src "$@"; }
linux_cargo() { SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" "$@"; }
gate_skips() {
  local switch=${prefix}_SKIP_$1
  [ "${!switch:-0}" = 1 ]
}

# gate_start <gate>: refreshes /src with this checkout, checks that the container is the locked
# oracle, and writes the dumps with the gate's gen.R.
gate_start() {
  name=$1
  prefix=$(tr 'a-z-' 'A-Z_' <<<"$name")_GATE
  here=oracle/probes/$name-gate
  results=$root/$here/results
  dumps=/$name-gate
  export PYSUSIE_CONTAINER=${PYSUSIE_CONTAINER:-pysusie-x86-$(basename "$root")}
  container=$PYSUSIE_CONTAINER
  failed=0
  mkdir -p "$results" || exit 1

  linux_cargo --version >&2 || exit 1
  in_src "$container" Rscript --vanilla oracle/manifest.R > /dev/null \
    || { echo "the container is not the locked oracle" >&2; exit 1; }
  if ! gate_skips GEN; then
    in_src "$container" rm -rf "$dumps" || exit 1
    # The trace() chatter and susieR's hints are filtered out; R's errors and warnings are not.
    in_src "$container" Rscript --vanilla "$here/gen.R" "$dumps" 2>&1 \
      | sed -E '/^(Tracing|Untracing|\[1\]|HINT)/d' >&2 || exit 1
  fi
}

# gate_copy <table>...: copies tables from the dumps into results/.
gate_copy() {
  local table
  for table in "$@"; do docker cp "$container:$dumps/$table" "$results/$table" || exit 1; done
}

# gate_c: compiles crates/susie-lapack/fortran under each flag set with the gate's probe.c, and
# compares it with the dumps.
gate_c() {
  if gate_skips C; then return; fi
  in_src -e GATE_PROBE="/src/$here/probe.c" -e EIGEN_GATE_BUILD="/tmp/$name-gate-build" "$container" \
    sh oracle/probes/eigen-gate/container-gate.sh crates/susie-lapack "$dumps" > /dev/null || failed=1
}

# gate_copy_c [<kernel>]...: copies the tables of gate_c, one per flag set and kernel. It comes
# after gate_rust, since a probe that did not build leaves no tables and stops the gate here.
gate_copy_c() {
  local tag kernel
  if gate_skips C; then return; fi
  gate_copy flags.txt fma.txt summary.txt
  [ $# -gt 0 ] || set -- ''
  for tag in A B Blto V O0 O3v3 O2fma; do
    for kernel in "$@"; do gate_copy "result_${kernel:+${kernel}_}$tag.tsv"; done
  done
}

# gate_rust <pattern>: runs the gate's Rust test on the dumps, and keeps the lines that match.
gate_rust() {
  local test=${name//-/_}_gate
  linux_cargo --config "env.SUSIE_${prefix}_DIR=\"$dumps\"" \
    test -p susie-core --release --test "$test" -- \
    --ignored --exact "${test}_dumps_match_bit_for_bit" --nocapture \
    | tee /dev/stderr | grep -E "$1" > "$results/rust.txt" || failed=1
}

# gate_finish: its status says whether the C probe and the Rust test passed.
gate_finish() {
  gate_skips C || cat "$results/summary.txt"
  cat "$results/rust.txt"
  [ "$failed" -eq 0 ]
}
