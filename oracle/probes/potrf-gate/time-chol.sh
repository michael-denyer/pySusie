#!/usr/bin/env bash
# Times R's chol() and the port's on the potrf gate's positive definite inputs of orders 129, 513
# and 1025, in the container of oracle/kernels/test-linux.sh, from the dumps run-gate.sh left in
# /potrf-gate. Under Rosetta the numbers are development numbers.
#
#   oracle/probes/potrf-gate/time-chol.sh
set -u
set -o pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
docker exec -w /src "$container" Rscript --vanilla oracle/probes/potrf-gate/time-chol.R /potrf-gate || exit 1
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" \
  --config "env.SUSIE_POTRF_GATE_DIR=\"/potrf-gate\"" \
  test -p susie-core --release --test potrf_gate -- --ignored --exact chol_timing_above_order_64 --nocapture \
  | grep '^port chol'
