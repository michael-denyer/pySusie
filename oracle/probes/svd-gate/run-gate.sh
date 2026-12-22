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
# shellcheck source=oracle/probes/gate.sh
. "$root/oracle/probes/gate.sh"

gate_start svd
gate_c
gate_rust '^svd gate, Rust'
gate_copy manifest.tsv gen.log result_rust.tsv
gate_copy_c
gate_finish
