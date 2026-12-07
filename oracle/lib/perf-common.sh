#!/usr/bin/env bash
# Shared numeric parsing and summary helpers for oracle/**/perf*.sh probes.
# shellcheck shell=bash

field() { awk -v k="$1" '$1 == k {print $2}'; }
perf_matches() { python3 "${BASH_SOURCE[0]%/*}/perf-compare.py" "$@"; }
median() { printf '%s\n' "$@" | sort -g | awk '{a[NR] = $1} END {print (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2}'; }
largest() { printf '%s\n' "$@" | sort -g | tail -1; }
join() { local IFS=,; echo "$*"; }
