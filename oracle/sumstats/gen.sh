#!/usr/bin/env bash
# Regenerates PR4's own golden cases (oracle/sumstats/cases/) from the oracle image into
# tests/fixtures/sumstats/, where they are committed beside the fixtures copied from the locked corpus.
#
#   oracle/sumstats/gen.sh
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
dest=$root/tests/fixtures/sumstats
work=$(mktemp -d "${TMPDIR:-/tmp}/susie-sumstats.XXXXXX") || exit 1
SUSIE_ORACLE_OUT="$work" "$root/oracle/run.sh" oracle/sumstats/gen.R || exit 1
mkdir -p "$dest" || exit 1
for s in sumstats-fit sumstats-track sumstats-maf sumstats-lowrank; do
  [ -d "$work/sumstats/$s" ] || { echo "no $s in the oracle output" >&2; exit 1; }
  rm -rf "${dest:?}/$s"
  mv "$work/sumstats/$s" "$dest/" || exit 1
done
echo "wrote sumstats-fit, sumstats-track, sumstats-maf and sumstats-lowrank to $dest" >&2
