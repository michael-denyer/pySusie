#!/bin/bash
# Runs formal checks under formal/ with the helpers of the agent-formal-verify skill:
#   - TLA+: everystate over each tla/<Name>.matrix, the mutation runner over each
#     tla/<Name>.mutations, and the replay of vectors/ibss_control.json through IBSSLoop (with
#     ibss_replay.mutations);
#   - Lean: the Lean build of lean/ with its axiom audit and frozen statements, the mutation runner
#     over each lean/Model/<Name>.mutations, and the replay of vectors/cs.json through Lean.
#
# Usage: FORMAL_VERIFY_DIR=<agent-formal-verify checkout>/skills/formal-verify bash formal/check.sh [--tla | --lean]
#
# Needs Python 3, everystate on PATH (or named by EVERYSTATE) at the version formal.yml pins, and the
# Lean toolchain that `setup.sh lean formal/lean` installs. An unset or blank TLC_ENGINE means
# everystate; TLC_ENGINE=tlc runs TLC instead, which needs Java and the TLC jar that `setup.sh tla`
# verifies. The first run fetches Mathlib's prebuilt files with `lake exe cache get`. The committed
# vectors are read as they are: formal/vectors/regen.sh regenerates them in the oracle image and is
# not part of this check. Exits 0 when every check passed, 1 when a check failed, 3 when a tool is
# missing so a check could not run, and 2 on a usage error.
set -uo pipefail

mode=all
case ${1:-} in
  "") ;;
  --tla) mode=tla ;;
  --lean) mode=lean ;;
  *)
    echo "usage: FORMAL_VERIFY_DIR=<agent-formal-verify checkout>/skills/formal-verify bash formal/check.sh [--tla | --lean]" >&2
    exit 2
    ;;
esac
if (($# > 1)); then
  echo "usage: FORMAL_VERIFY_DIR=<agent-formal-verify checkout>/skills/formal-verify bash formal/check.sh [--tla | --lean]" >&2
  exit 2
fi

skill=${FORMAL_VERIFY_DIR:-}
if [[ -z $skill || ! -f $skill/scripts/setup.sh ]]; then
  echo "usage: FORMAL_VERIFY_DIR=<agent-formal-verify checkout>/skills/formal-verify bash formal/check.sh [--tla | --lean]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
engine=${TLC_ENGINE:-}
engine=${engine//[[:space:]]/}
export TLC_ENGINE=${engine:-everystate}

command -v python3 > /dev/null || { echo "UNAVAILABLE python3 is not on PATH"; exit 3; }

shopt -s nullglob
matrices=("$here"/tla/*.matrix)
tla_mutations=("$here"/tla/*.mutations)
lean_mutations=("$here"/lean/Model/*.mutations)

# A failed check outranks a missing tool, which outranks a pass.
status=0
note() {
  case $1 in
    0) ;;
    3) if ((status == 0)); then status=3; fi ;;
    *) status=1 ;;
  esac
}

mutate() {
  local file
  for file; do
    echo "== mutations ${file#"$here"/}"
    python3 "$skill/scripts/mutate.py" "$file"
    note $?
  done
}

# Unpacks only the prebuilt files that are missing, so it is quick once they are in place, and
# fetches the ones a Mathlib bump in lake-manifest.json needs.
mathlib_cache() {
  command -v lake > /dev/null || { echo "UNAVAILABLE lake is not on PATH; install elan"; return 3; }
  (cd "$here/lean" && lake exe cache get)
}

if [[ $mode == all || $mode == tla ]]; then
  bash "$skill/scripts/setup.sh" tla || exit $?
  if ((${#matrices[@]} == 0)); then
    echo "check.sh: no <Name>.matrix under $here/tla, so nothing was checked" >&2
    exit 1
  fi
  for matrix in "${matrices[@]}"; do
    if [[ ! -f ${matrix%.matrix}.mutations ]]; then
      echo "check.sh: missing ${matrix%.matrix}.mutations for $matrix" >&2
      note 1
    fi
    echo "== model check ${matrix#"$here"/}"
    bash "$skill/scripts/tlc-matrix.sh" "$matrix"
    note $?
  done
  mutate "${tla_mutations[@]}"
  echo "== replay vectors/ibss_control.json through IBSSLoop"
  python3 "$here/vectors/check_ibss.py" "$skill" --mutants "$here/vectors/ibss_replay.mutations"
  note $?
fi

if [[ $mode == all || $mode == lean ]]; then
  echo "== Mathlib cache"
  mathlib_cache
  cache=$?
  note $cache
  if ((cache == 0)); then
    echo "== Lean build, axiom audit and frozen statements"
    bash "$skill/scripts/lean-check.sh" "$here/lean"
    note $?
    echo "== replay vectors/cs.json through the Lean definitions"
    python3 "$here/vectors/check_cs.py"
    note $?
    mutate "${lean_mutations[@]}"
  else
    echo "== Lean checks skipped: the Lean build, vectors/cs.json and the Lean mutations did not run"
  fi
fi

exit "$status"
