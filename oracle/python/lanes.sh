#!/usr/bin/env bash
# PR6's live lanes: the Python package, installed from its wheel in the amd64 test container,
# against the locked milestone 1 corpus.
#
#   oracle/python/lanes.sh <corpus-dir> <report-dir> [step ...]
#
# <corpus-dir> holds the slices `oracle/run.sh oracle/gen_corpus.R <slices>` writes under
# out/corpus. Steps run in the order given; the default is every step.
#
#   build     build the wheel and install it into /lanes-py/venv (oracle/python/wheel.sh)
#   install-wheel  install a pre-built wheel ($SUSIE_WHEEL_PATH, or the single wheel in
#                  ${SUSIE_WHEEL_OUT:-$root/out/wheels}) into /lanes-py/venv
#   corpus    copy <corpus-dir> into the container
#   pytest    python/tests against the installed wheel               -> pytest.log
#   regress   lane 1: every slice through `python -m susie_parity` -> regress.json
#   fuzz      gen_fuzz.R's seeds through `python -m susie_parity`  -> fuzz.json
#   control   negative control: one flipped bit must fail every case  -> control.json
#   control-m1   the same for the remaining milestone 1 slices        -> control-m1.json
#   control-m2a  the same for the milestone 2a slices                 -> control-m2a.json
#   control-m2b  the same for the milestone 2b slices (oracle/m2b/control.py) -> control-m2b.json
#   control-m3   the same for the milestone 3 slices                  -> control-m3.json
#   lane4-m2b  the flipped allele of SummaryConsistency is the only one flagged -> lane4.json
#   links     the installed extension needs no libgfortran           -> links.txt
#   perf-m2b  wall time and peak memory of susie_rss_lambda (oracle/m2b/perf.sh)
#   lambda-x  PR9h's slice alone through `python -m susie_parity`  -> lambda-x-python.json
#   perf-lambda-x  susie_rss_lambda with X on N3finemapping (oracle/m3/perf-lambda-x.sh)
#   inf       PR9i's slices through `python -m susie_parity`       -> inf-python.json
#   perf-inf  susie and susie_ss with unmappable_effects = "inf" on N3finemapping
#             (oracle/m3/perf-inf.sh)
#   panels    PR9j's slices through `python -m susie_parity`      -> panels-python.json
#   perf-panels  susie_rss with the vignette's two R panels (oracle/m3/perf-panels.sh)
#   ash       PR9l's slices through `python -m susie_parity`       -> ash-python.json
#   perf-ash  susie with unmappable_effects = "ash" on unmappable_data (oracle/m3/perf-ash.sh)
#   vignette  the vignettes' calls and sparse sufficient statistics  -> vignette-*.json, sparse-suff-stat.json
#   layouts   lane 4: array layouts and peak memory                   -> layouts.json
#   loci      lane 6: concurrent loci against serial fits             -> loci.json
#   perf      wall time and peak memory of susie_rss (perf.sh)        -> perf-<dataset>.json
#
# On Apple Silicon the container runs under Rosetta: development only, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${PYSUSIE_CONTAINER:-pysusie-x86-$(basename "$root")}
export PYSUSIE_CONTAINER=$container
if [ $# -lt 2 ]; then
  echo "usage: oracle/python/lanes.sh <corpus-dir> <report-dir> [step ...]" >&2
  exit 2
fi
corpus=$1
report_dir=$2
shift 2
[ $# -eq 0 ] && set -- build corpus pytest regress control control-m1 control-m2a control-m2b \
  control-m3 lane4-m2b vignette layouts loci links perf
mkdir -p "$report_dir" || exit 1

python=/lanes-py/venv/bin/python
# shellcheck source=oracle/lib/slices.sh
. "$root/oracle/lib/slices.sh"
# Sets $picked to `group_slices "$@"`, or exits with its message.
use_slices() {
  local line
  line=$(group_slices "$@") || exit 1
  read -ra picked <<< "$line"
}
# Runs from /tmp, so `pysusie` is the installed wheel and never the source tree.
in_container() {
  docker exec -i -w /tmp -e PYTHONPATH=/src/tools/parity_py \
    -e SUSIE_PARITY_BIN=/lanes-py/bin/parity "$container" "$@"
}
fetch() {
  docker exec "$container" cat "/lanes-py/report/$1" > "$report_dir/$1"
}
# Removes a report from both sides, so a step that writes nothing cannot pass on an earlier run's.
stale() {
  rm -f "$report_dir/$1"
  in_container rm -f "/lanes-py/report/$1"
}
# Runs `python -m susie_parity` over one or more slices and fetches its JSON report.
run_parity() {
  local report=$1
  shift
  stale "$report" || return 1
  local args=()
  local s
  for s in "$@"; do
    args+=(--corpus "/lanes-py/corpus/$s")
  done
  in_container "$python" -m susie_parity "${args[@]}" --report "/lanes-py/report/$report" || status=1
  fetch "$report" || status=1
}

status=0
for step in "$@"; do
  echo "== $step" >&2
  case $step in
    build)
      "$root/oracle/python/wheel.sh" >&2 || exit 1
      ;;
    install-wheel)
      if [ -n "${SUSIE_WHEEL_PATH:-}" ]; then
        wheel=$SUSIE_WHEEL_PATH
      else
        wheel_dir=${SUSIE_WHEEL_OUT:-$root/out/wheels}
        shopt -s nullglob
        wheels=("$wheel_dir"/*.whl)
        shopt -u nullglob
        if [ ${#wheels[@]} -ne 1 ]; then
          echo "expected exactly one wheel in $wheel_dir, found ${#wheels[@]}" >&2
          exit 2
        fi
        wheel=${wheels[0]}
      fi
      "$root/oracle/python/wheel.sh" --wheel "$wheel" >&2 || exit 1
      ;;
    corpus)
      [ -d "$corpus" ] || { echo "missing $corpus" >&2; exit 2; }
      in_container sh -c 'rm -rf /lanes-py/corpus && mkdir -p /lanes-py/corpus /lanes-py/report' || exit 1
      COPYFILE_DISABLE=1 tar -C "$corpus" -cf - . | in_container tar -C /lanes-py/corpus -xf - || exit 1
      ;;
    pytest)
      # The tests import the installed wheel; only python/tests comes from the source tree.
      in_container sh -c "cd /src && $python -m pytest -p no:cacheprovider --rootdir /src python/tests" \
        2>&1 | tee "$report_dir/pytest.log" >&2 || status=1
      ;;
    regress)
      stale regress.json || exit 1
      # shellcheck disable=SC2016  # $s and $1 expand inside the container bash.
      in_container bash -c '
        args=()
        # The *-gaps slices record what the package refuses; Rust tests check the refusals.
        while read -r kind s _; do
          [ "$kind" = slice ] || continue
          case "$s" in *-gaps) continue ;; esac
          args+=(--corpus "/lanes-py/corpus/$s")
        done < /src/oracle/corpus.lock
        "$1" -m susie_parity "${args[@]}" --report /lanes-py/report/regress.json
      ' -- "$python" || status=1
      fetch regress.json || status=1
      ;;
    fuzz)
      # <corpus-dir> is gen_fuzz.R's out/fuzz. Every drawn fuzz case targets an exposed entry point,
      # so a seed slice with zero matched cases or any not_exposed case fails.
      stale fuzz.json || exit 1
      # shellcheck disable=SC2016  # $s and $1 expand inside the container bash.
      in_container bash -c '
        args=()
        if [ -n "$2" ]; then args+=(--expected-count "$2"); fi
        for s in /lanes-py/corpus/*/; do args+=(--corpus "$s"); done
        "$1" -m susie_parity "${args[@]}" --report /lanes-py/report/fuzz.json
      ' -- "$python" "${COUNT:-}" || status=1
      fetch fuzz.json || status=1
      in_container "$python" -I -c '
import json, sys
slices = json.load(open(sys.argv[1]))["slices"]
empty = [s["slice"] for s in slices if s["matched"] == 0]
unexposed = [
    "%s (%d)" % (s["slice"], len(s["not_exposed"])) for s in slices if s["not_exposed"]
]
if empty:
    sys.exit("no case matched in " + ", ".join(empty))
if unexposed:
    sys.exit("unexposed fuzz cases in " + ", ".join(unexposed))' /lanes-py/report/fuzz.json || status=1
      ;;
    control)
      # Every case with an `alpha` must fail once one of its bits is flipped, so the command
      # exits 1 here; check-control.py confirms that each fit failed on exactly that field.
      stale control.json || exit 1
      in_container sh -c "
        $python -m susie_parity --corpus /lanes-py/corpus/rss-datasets \
          --corpus /lanes-py/corpus/ind-datasets --corpus /lanes-py/corpus/ss-datasets \
          --flip-bit alpha --report /lanes-py/report/control.json"
      [ $? -eq 1 ] || { echo "the flipped-bit run did not fail" >&2; status=1; }
      fetch control.json || status=1
      in_container "$python" /src/oracle/python/check-control.py /lanes-py/report/control.json || status=1
      ;;
    control-m1)
      # The remaining milestone 1 slices the package exposes, through control.py (which skips
      # error cases, init_only cases and integer-only getters): not the constructors, and not
      # the *-datasets slices, which the control step covers.
      use_slices m1 drop 'ctor-* *-datasets'
      stale control-m1.json || exit 1
      in_container "$python" /src/oracle/m2b/control.py /lanes-py/corpus \
        /lanes-py/report/control-m1.json "${picked[@]}" || status=1
      fetch control-m1.json || status=1
      ;;
    control-m2a)
      use_slices m2a
      stale control-m2a.json || exit 1
      in_container "$python" /src/oracle/m2b/control.py /lanes-py/corpus \
        /lanes-py/report/control-m2a.json "${picked[@]}" || status=1
      fetch control-m2a.json || status=1
      ;;
    control-m2b)
      use_slices m2b
      stale control-m2b.json || exit 1
      in_container "$python" /src/oracle/m2b/control.py /lanes-py/corpus \
        /lanes-py/report/control-m2b.json "${picked[@]}" || status=1
      fetch control-m2b.json || status=1
      ;;
    lane4-m2b)
      stale lane4.json || exit 1
      in_container "$python" /src/oracle/m2b/lane4.py /lanes-py/corpus /lanes-py/report/lane4.json \
        || status=1
      fetch lane4.json || status=1
      ;;
    links)
      # The vendored LAPACK is linked statically with its own runtime shim, so the extension
      # must name no Fortran runtime and leave no _gfortran_ symbol undefined.
      # shellcheck disable=SC2016  # $so expands inside the container shell.
      in_container sh -c '
        so=$(find /lanes-py/venv -name "_core*.so") || exit 1
        [ -f "$so" ] || { echo "expected exactly one extension, got: $so"; exit 1; }
        bash /src/tools/wheel/check-links.sh "$so"
      ' > "$report_dir/links.txt" 2>&1 || status=1
      cat "$report_dir/links.txt" >&2
      ;;
    perf-m2b)
      "$root/oracle/m2b/perf.sh" "$report_dir" 7 || status=1
      ;;
    control-m3)
      # The same control on the milestone 3 slices, except the *-gaps refusals and the kernel
      # and probe slices, which control.py does not cover. A new slice is in by default, and
      # fails here until control.py catches a flip in it or it joins this exclusion.
      use_slices m3 drop '*-gaps *-kernels spearman svd chol-pivot solve logsumexp potrf cov2cor
        panels-stage1 panels-errors'
      stale control-m3.json || exit 1
      in_container "$python" /src/oracle/m2b/control.py /lanes-py/corpus \
        /lanes-py/report/control-m3.json "${picked[@]}" || status=1
      fetch control-m3.json || status=1
      ;;
    perf-m3)
      "$root/oracle/m3/perf.sh" "$report_dir" 7 || status=1
      ;;
    perf-samples)
      "$root/oracle/m3/perf-samples.sh" "$report_dir" 7 || status=1
      ;;
    perf-mixture)
      "$root/oracle/m3/perf-mixture.sh" "$report_dir" 7 || status=1
      ;;
    perf-slot)
      "$root/oracle/m3/perf-slot.sh" "$report_dir" 7 || status=1
      ;;
    perf-mismatch)
      "$root/oracle/m3/perf-mismatch.sh" "$report_dir" 7 || status=1
      ;;
    perf-mrash)
      "$root/oracle/m3/perf-mrash.sh" "$report_dir" 7 || status=1
      ;;
    lambda-x)
      use_slices m3 pick 'lambda-x'
      run_parity lambda-x-python.json "${picked[@]}" || exit 1
      ;;
    perf-lambda-x)
      "$root/oracle/m3/perf-lambda-x.sh" "$report_dir" 7 || status=1
      ;;
    perf-outcome)
      "$root/oracle/m3/perf-outcome.sh" "$report_dir" 7 || status=1
      ;;
    inf)
      use_slices m3 pick 'inf inf-* chol-pivot solve logsumexp' drop '*-gaps'
      run_parity inf-python.json "${picked[@]}" || exit 1
      ;;
    perf-inf)
      "$root/oracle/m3/perf-inf.sh" "$report_dir" 7 || status=1
      ;;
    ash)
      use_slices m3 pick 'ash ash-*' drop '*-gaps'
      run_parity ash-python.json "${picked[@]}" || exit 1
      ;;
    perf-ash)
      "$root/oracle/m3/perf-ash.sh" "$report_dir" 7 || status=1
      ;;
    sparse)
      use_slices m3 pick 'sparse sparse-*' drop '*-gaps'
      run_parity sparse-python.json "${picked[@]}" || exit 1
      ;;
    perf-sparse)
      "$root/oracle/m3/perf-sparse.sh" "$report_dir" 7 || status=1
      ;;
    panels)
      use_slices m3 pick 'panels panels-* potrf cov2cor' drop '*-gaps'
      run_parity panels-python.json "${picked[@]}" || exit 1
      ;;
    perf-panels)
      "$root/oracle/m3/perf-panels.sh" "$report_dir" 7 || status=1
      ;;
    vignette)
      # The oracle writes the vignette and sparse statistics cases in this same container. The
      # progress table of `verbose = TRUE` embeds memory use, so both sides drop its lines.
      docker exec -w /src "$container" Rscript --vanilla oracle/python/gen.R >&2 || exit 1
      for v in vignette-finemapping vignette-rss sparse-suff-stat; do
        stale "$v.json" || exit 1
        in_container "$python" -m susie_parity --corpus "/src/out/python/$v" \
          --ignore-message-prefix 'iter ' --ignore-message-prefix ' ' \
          --report "/lanes-py/report/$v.json" || status=1
        fetch "$v.json" || status=1
      done
      ;;
    layouts | loci)
      # Both read the p = 5000 matrix the oracle's perf script writes.
      in_container test -f /lanes-py/perf/sim5000/R.f64 \
        || docker exec -w /src "$container" Rscript --vanilla oracle/sumstats/perf.R sim5000 /lanes-py/perf/sim5000 >&2 \
        || exit 1
      stale "$step.json" || exit 1
      in_container "$python" "/src/oracle/python/$step.py" /lanes-py/corpus /lanes-py/report || status=1
      fetch "$step.json" || status=1
      ;;
    perf)
      for dataset in N3finemapping sim5000; do
        "$root/oracle/python/perf.sh" "$report_dir" "$dataset" 7 || status=1
      done
      ;;
    *)
      echo "unknown step $step" >&2
      exit 2
      ;;
  esac
done
exit "$status"
