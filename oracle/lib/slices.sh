#!/usr/bin/env bash
# The corpus slices of each group, for the lane scripts. A slice is its case files:
# oracle/cases/<slice>/ for an m1 slice, oracle/cases/<group>/<slice>.json for an m2a, m2b or m3
# slice. crates/test-harness/src/corpus_slices.rs reads the same layout for the Rust tests.
# Each function prints slice names on one line, separated by spaces, and fails with a message
# that names the slice or pattern at fault.
# shellcheck shell=bash

slices_root=$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)

# group_slices <group> [pick|drop '<pattern> ...'] ...: the slices of m1, m2a, m2b or m3, sorted
# bytewise; each pick keeps only those that match one of its glob patterns, and each drop only
# those that match none. Fails when the group has no slice, when a slice has no line in
# oracle/corpus.lock, when a pattern matches no slice of the group (a stale name) and when no
# slice is left.
group_slices() {
  local group=$1 cases=$slices_root/oracle/cases lock=$slices_root/oracle/corpus.lock
  local names=() path name
  case $group in
    m1)
      for path in "$cases"/*/; do
        [ -d "$path" ] || continue
        name=${path%/}
        name=${name##*/}
        case $name in m2a | m2b | m3) ;; *) names+=("$name") ;; esac
      done
      ;;
    m2a | m2b | m3)
      for path in "$cases/$group"/*.json; do
        [ -e "$path" ] || continue
        name=${path##*/}
        names+=("${name%.json}")
      done
      ;;
    *)
      echo "unknown slice group $group" >&2
      return 2
      ;;
  esac
  [ ${#names[@]} -gt 0 ] || { echo "no $group slices under $cases" >&2; return 1; }
  local locked
  locked=" $(awk '$1 == "slice" {printf "%s ", $2}' "$lock")" || return 1
  for name in "${names[@]}"; do
    case $locked in
      *" $name "*) ;;
      *)
        echo "slice $name has case files but no line in $lock; regenerate the lock" >&2
        return 1
        ;;
    esac
  done
  local sorted
  sorted=$(printf '%s\n' "${names[@]}" | LC_ALL=C sort | tr '\n' ' ') || return 1
  read -ra names <<< "$sorted"
  shift
  while [ $# -gt 0 ]; do
    if [ $# -lt 2 ] || { [ "$1" != pick ] && [ "$1" != drop ]; }; then
      echo "usage: group_slices <group> [pick|drop '<pattern> ...'] ..." >&2
      return 2
    fi
    sorted=$(_filter_slices "$1" "$2" "${names[@]}") || return 1
    read -ra names <<< "$sorted"
    shift 2
  done
  echo "${names[*]}"
}

_filter_slices() {
  local mode=$1 patterns slice pattern hit out=() matched
  read -ra patterns <<< "${2//$'\n'/ }"
  shift 2
  for pattern in "${patterns[@]}"; do
    matched=0
    for slice in "$@"; do
      # shellcheck disable=SC2254  # $pattern is a glob on purpose.
      case $slice in $pattern) matched=1 ;; esac
    done
    [ $matched = 1 ] || { echo "no slice matches $pattern" >&2; return 1; }
  done
  for slice in "$@"; do
    hit=0
    for pattern in "${patterns[@]}"; do
      # shellcheck disable=SC2254
      case $slice in $pattern) hit=1 ;; esac
    done
    if { [ "$mode" = pick ] && [ $hit = 1 ]; } || { [ "$mode" = drop ] && [ $hit = 0 ]; }; then
      out+=("$slice")
    fi
  done
  [ ${#out[@]} -gt 0 ] || { echo "no slice is left after $mode '${patterns[*]}'" >&2; return 1; }
  echo "${out[*]}"
}
