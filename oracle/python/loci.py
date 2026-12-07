"""PR6 lane 6: independent loci fitted concurrently, against their serial fits.

    python loci.py <corpus-dir> <report-dir>          writes <report-dir>/loci.json

The loci are the fit cases of the `rss-datasets` and `rss-lowrank` slices. Each is fitted
serially, then all together with `susie_rs.fit_loci` under budgets of 1, 4 and 16 threads, and
every number of every fit is compared by bit pattern. A second batch fits the p = 5000 matrix
`oracle/sumstats/perf.R sim5000` wrote as two loci under a budget of 4, so each fit's kernels
run on two threads. The report records the container's cores and the most OS threads the
process held, and fails when the batches held too few threads to have run in parallel. That
the interpreter lock is released during a fit is a Python test's claim, not this lane's.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
from layouts import case_dirs, digest

import susie_rs
from susie_parity import NotExposed, _arguments
from susie_rs import SusieWarning
from susie_rs._fit import _cores

SLICES = ("rss-datasets", "rss-lowrank")


class _DarwinProcTaskInfo(ctypes.Structure):
    _fields_ = [
        ("pti_virtual_size", ctypes.c_uint64),
        ("pti_resident_size", ctypes.c_uint64),
        ("pti_total_user", ctypes.c_uint64),
        ("pti_total_system", ctypes.c_uint64),
        ("pti_threads_user", ctypes.c_uint64),
        ("pti_threads_system", ctypes.c_uint64),
        ("pti_policy", ctypes.c_int32),
        ("pti_faults", ctypes.c_int32),
        ("pti_pageins", ctypes.c_int32),
        ("pti_cow_faults", ctypes.c_int32),
        ("pti_messages_sent", ctypes.c_int32),
        ("pti_messages_received", ctypes.c_int32),
        ("pti_syscalls_mach", ctypes.c_int32),
        ("pti_syscalls_unix", ctypes.c_int32),
        ("pti_csw", ctypes.c_int32),
        ("pti_threadnum", ctypes.c_int32),
        ("pti_numrunning", ctypes.c_int32),
        ("pti_priority", ctypes.c_int32),
    ]


_DARWIN_LIBSYSTEM: ctypes.CDLL | None = None


def _darwin_libsystem() -> ctypes.CDLL:
    global _DARWIN_LIBSYSTEM
    if _DARWIN_LIBSYSTEM is None:
        lib = ctypes.CDLL("libSystem.B.dylib")
        lib.proc_pidinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.proc_pidinfo.restype = ctypes.c_int
        _DARWIN_LIBSYSTEM = lib
    return _DARWIN_LIBSYSTEM


def os_threads() -> int:
    if Path("/proc/self/task").exists():
        return len(os.listdir("/proc/self/task"))
    if sys.platform == "darwin":
        lib = _darwin_libsystem()
        info = _DarwinProcTaskInfo()
        # PROC_PIDTASKINFO = 4 in <sys/proc_info.h>.
        ret = lib.proc_pidinfo(os.getpid(), 4, 0, ctypes.byref(info), ctypes.sizeof(info))
        if ret != ctypes.sizeof(info):
            raise RuntimeError(f"proc_pidinfo returned {ret}, expected {ctypes.sizeof(info)}")
        return int(info.pti_threadnum)
    raise RuntimeError(f"unsupported platform for OS thread counting: {sys.platform}")


def watched(call):
    """Run `call` and return its result with the most OS threads the process held meanwhile."""
    peak = os_threads()
    done = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not done.wait(0.002):
            peak = max(peak, os_threads())

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        result = call()
    finally:
        done.set()
        sampler.join()
    return result, peak


def corpus_loci(corpus: Path) -> tuple[list[str], list[dict]]:
    names, loci = [], []
    for slice_name, case_dir in case_dirs(corpus, SLICES):
        manifest = json.loads((case_dir / "manifest.json").read_text())
        try:
            arguments = _arguments(manifest, case_dir)
        except NotExposed:
            continue
        names.append(f"{slice_name}/{case_dir.name}")
        loci.append({**arguments, "seed": manifest["seed"]})
    return names, loci


def compare(names: list[str], serial: list[tuple], loci: list[dict], budget: int) -> dict:
    fits, threads = watched(lambda: susie_rs.fit_loci(susie_rs.susie_rss, loci, n_threads=budget))
    differing = [
        name for name, one, other in zip(names, serial, fits, strict=True) if one != digest(other)
    ]
    workers = min(len(loci), budget)
    print(
        f"budget {budget}: {len(loci) - len(differing)} of {len(loci)} loci bit-identical to "
        f"serial, {workers} workers with {budget // workers} kernel thread(s) each, "
        f"peak {threads} OS threads"
    )
    return {
        "n_threads": budget,
        "loci": len(loci),
        "identical": len(loci) - len(differing),
        "differing": differing,
        "workers": workers,
        "kernel_threads_per_locus": budget // workers,
        "peak_os_threads": threads,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Concurrent loci parity check.")
    parser.add_argument(
        "--perf-dir",
        type=Path,
        default=Path("/lanes-py/perf/sim5000"),
        help="directory holding sim5000 R.f64, z.f64 and n.txt",
    )
    parser.add_argument("corpus", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    corpus, report_dir, dump = args.corpus, args.report_dir, args.perf_dir
    warnings.simplefilter("ignore", SusieWarning)
    idle = os_threads()

    names, loci = corpus_loci(corpus)
    serial = [digest(susie_rs.susie_rss(**locus, n_threads=1)) for locus in loci]
    runs = [compare(names, serial, loci, budget) for budget in (1, 4, 16)]

    z = np.fromfile(dump / "z.f64", dtype="<f8")
    p = z.size
    R = np.memmap(dump / "R.f64", dtype="<f8", mode="r", shape=(p, p), order="F")
    wide = [{"z": z, "R": R, "n": int((dump / "n.txt").read_text()), "L": 10, "seed": 1}] * 2
    wide_serial = [digest(susie_rs.susie_rss(**locus, n_threads=1)) for locus in wide]
    wide_run = compare(["sim5000-a", "sim5000-b"], wide_serial, wide, 4)

    ok = all(r["identical"] == r["loci"] for r in (*runs, wide_run))
    # Beside the idle threads and the sampler, a budget of 4 over nine loci must hold four
    # workers at once, and two wide loci with two kernel threads each hold two workers and at
    # least one scoped kernel thread. A batch that ran its loci one after another holds fewer.
    parallel = (
        runs[1]["peak_os_threads"] >= idle + 1 + runs[1]["workers"]
        and wide_run["peak_os_threads"] >= idle + 1 + wide_run["workers"] + 1
    )
    report = {
        "slices": list(SLICES),
        "loci": names,
        "cores": _cores(),
        "os_threads_idle": idle,
        "runs": runs,
        "wide_run": wide_run,
        "ran_in_parallel": parallel,
        "pass": ok and parallel,
    }
    (report_dir / "loci.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
