#!/bin/sh
# Lists the LAPACK source files a set of routines needs, by compiling each and following its
# undefined symbols. Runs where gfortran is, such as the test container.
#
#   closure.sh <lapack-3.12.0 source tree> <routine> [<routine> ...]
#
# Prints FILE <path> for every source file reached and EXT <symbol> for every symbol no LAPACK
# or BLAS file defines (the Fortran runtime, libm, libc). FFLAGS overrides the default flags,
# the ones crates/susie-lapack compiles with. The objects go to a new temporary directory.
set -u
src=$1
shift
work=$(mktemp -d) || exit 1
cd "$work" || exit 1
gfortran -c -O2 -frecursive -fPIC -ffp-contract=off "$src/SRC/la_constants.f90" "$src/SRC/la_xisnan.F90" || exit 1
todo="$*"
seen=""
find_src() {
  for d in SRC BLAS/SRC INSTALL; do
    for e in f f90 F90 F; do
      if [ -f "$src/$d/$1.$e" ]; then echo "$d/$1.$e"; return; fi
    done
  done
}
while [ -n "$todo" ]; do
  # shellcheck disable=SC2086  # the to-do list is a word list.
  set -- $todo
  r=$1
  shift
  todo="$*"
  case " $seen " in *" $r "*) continue ;; esac
  seen="$seen $r"
  f=$(find_src "$r")
  if [ -z "$f" ]; then echo "NOSRC $r"; continue; fi
  echo "FILE $f"
  # shellcheck disable=SC2086  # the flag string is a word list.
  gfortran -c ${FFLAGS:--O2 -frecursive -fPIC -ffp-contract=off} -o "$r.o" "$src/$f" || exit 1
  for s in $(nm -u "$r.o" | awk '{print $2}'); do
    case $s in
      *_) todo="$todo ${s%_}" ;;
      *) echo "EXT $s" ;;
    esac
  done
done
