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
#    EIGEN_GATE_SKIP_C=1 skips this step.
# 4. The Rust test eigen_gate reads the same dumps through susie-core's eigen_symmetric.
# The dumps (about 260 MB) stay in the container under /eigen-gate; only tables are committed.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
# shellcheck source=oracle/probes/gate.sh
. "$root/oracle/probes/gate.sh"

gate_start eigen
gate_c
gate_rust '^eigen gate, Rust'
gate_copy manifest.tsv gen.log
gate_copy_c
gate_finish
