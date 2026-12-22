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
# shellcheck source=oracle/probes/gate.sh
. "$root/oracle/probes/gate.sh"

gate_start potrf
gate_c
gate_rust '^(chol|chol2inv|backsolve|cov2cor) gate'
gate_copy gen.log {,result_rust_}{chol,chol2inv,backsolve,cov2cor}.tsv
gate_copy_c chol chol2inv backsolve
# The unblocked control must match every factor up to order 64 and miss one above it, or the
# set cannot tell the blocked route from the unblocked one.
gate_skips C \
  || awk '/^V: control, unblocked dpotrf2/ { if ($8 == $10 && $16 < $18) ok = 1 } END { exit !ok }' "$results/summary.txt" \
  || { echo "gate: the unblocked control does not separate the routes" >&2; failed=1; }
gate_finish
