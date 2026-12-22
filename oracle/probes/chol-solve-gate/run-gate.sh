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
# shellcheck source=oracle/probes/gate.sh
. "$root/oracle/probes/gate.sh"

gate_start chol-solve
gate_c
gate_rust '^(chol|solve|logSumExp) (gate|control)'
gate_copy gen.log {,result_rust_}{chol,solve,lse}.tsv
gate_copy_c chol solve
gate_finish
