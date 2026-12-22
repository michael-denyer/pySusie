#!/usr/bin/env bash
# The corpus slices of each group, for the lane scripts. A slice is its case files:
# oracle/cases/<slice>/ for an m1 slice, oracle/cases/<group>/<slice>.json for an m2a, m2b or m3
# slice. oracle/corpus-lanes.txt says which slices each corpus lane compares.
# crates/test-harness/src/corpus_slices.rs reads the same files for the Rust tests.
# Each function prints slice names on one line, separated by spaces, and fails with a message
# that names the slice or pattern at fault.
# shellcheck shell=bash

slices_root=$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)

# Prints "<group> <slice>" for every slice of the layout, and fails when the layout and
# oracle/corpus.lock disagree or two groups name the same slice.
_laid_out() {
  local cases=$slices_root/oracle/cases lock=$slices_root/oracle/corpus.lock
  local path name group pairs=() seen=" " locked
  for path in "$cases"/*/; do
    [ -d "$path" ] || continue
    name=${path%/}
    name=${name##*/}
    case $name in m2a | m2b | m3) ;; *) pairs+=("m1 $name") ;; esac
  done
  for group in m2a m2b m3; do
    for path in "$cases/$group"/*.json; do
      [ -e "$path" ] || continue
      name=${path##*/}
      pairs+=("$group ${name%.json}")
    done
  done
  locked=" $(awk '$1 == "slice" {printf "%s ", $2}' "$lock")" || return 1
  [ "$locked" != " " ] || { echo "$lock names no slice" >&2; return 1; }
  for path in "${pairs[@]}"; do
    name=${path#* }
    case $seen in *" $name "*)
      echo "slice $name has case files in two groups under $cases" >&2
      return 1
      ;;
    esac
    seen="$seen$name "
    case $locked in *" $name "*) ;; *)
      echo "slice $name has case files but no line in $lock; regenerate the lock" >&2
      return 1
      ;;
    esac
  done
  for name in $locked; do
    case $seen in *" $name "*) ;; *)
      echo "slice $name has a line in $lock but no case files under $cases" >&2
      return 1
      ;;
    esac
  done
  printf '%s\n' "${pairs[@]}"
}

# group_slices <group> [pick|drop '<pattern> ...'] ...: the slices of m1, m2a, m2b or m3, sorted
# bytewise; each pick keeps only those that match one of its glob patterns, and each drop only
# those that match none. Fails when the layout and the lock disagree, when the group has no
# slice, when a pattern matches no slice of the group (a stale name) and when no slice is left.
group_slices() {
  local group=$1 pairs sorted names
  case $group in
    m1 | m2a | m2b | m3) ;;
    *)
      echo "unknown slice group $group" >&2
      return 2
      ;;
  esac
  pairs=$(_laid_out) || return 1
  sorted=$(awk -v g="$group" '$1 == g {print $2}' <<< "$pairs" | LC_ALL=C sort | tr '\n' ' ') \
    || return 1
  read -ra names <<< "$sorted"
  [ ${#names[@]} -gt 0 ] || { echo "no $group slices under $slices_root/oracle/cases" >&2; return 1; }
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

# all_slices: every slice of the layout, group by group in the lock's order. Fails as
# group_slices does when the layout and the lock disagree.
all_slices() {
  local pairs group group_names names=()
  pairs=$(_laid_out) || return 1
  for group in m1 m2a m2b m3; do
    read -ra group_names <<< "$(awk -v g="$group" '$1 == g {print $2}' <<< "$pairs" | LC_ALL=C sort | tr '\n' ' ')"
    names+=(${group_names[@]+"${group_names[@]}"})
  done
  echo "${names[*]}"
}

# lane_slices <lane>: the slices of the lane's line in oracle/corpus-lanes.txt.
lane_slices() {
  local file=$slices_root/oracle/corpus-lanes.txt line group args=()
  line=$(awk -v l="$1" '$1 == l {$1 = ""; print; n++} END {exit n != 1}' "$file") || {
    echo "$file needs exactly one line for lane $1" >&2
    return 1
  }
  # The patterns are globs for group_slices to match, so the shell must not expand them here.
  set -f
  # shellcheck disable=SC2086  # the line splits into a group and pick and drop pairs.
  set -- $line
  set +f
  group=$1
  shift
  while [ $# -gt 0 ]; do
    [ $# -ge 2 ] || { echo "$file: lane line ends in a filter without patterns" >&2; return 1; }
    args+=("$1" "${2//,/ }")
    shift 2
  done
  group_slices "$group" ${args[@]+"${args[@]}"}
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
