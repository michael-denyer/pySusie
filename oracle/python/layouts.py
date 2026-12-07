"""PR6 lane 4: array layouts and peak memory, from the installed wheel.

    python layouts.py <corpus-dir> <report-dir>          writes <report-dir>/layouts.json
    python layouts.py --probe <dump-dir> <scenario>      one memory probe, as JSON on stdout

Part one reruns locked golden cases with every matrix argument handed over in another layout
of the same values (C-ordered, strided, read-only memory-mapped in either order) and compares
each fit with the oracle at tier A. float32 changes the values, so a float32 matrix is compared
with the fit of the same values widened to float64.

Part two measures, in a fresh process per scenario, how much private memory a `susie_rss` fit
adds when `R` is the p = 5000 matrix `oracle/sumstats/perf.R sim5000 <dump-dir>` wrote. A
memory-mapped file's pages are shared, not private, so `RssAnon` rises only by what the fit
allocates: one working `XtX` when `R` is read in place, and one more matrix when it is copied.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

import susie_parity as parity
import susie_rs
from susie_rs import _fit

SLICES = ("rss-datasets", "rss-lowrank", "rss-inputs", "ss-datasets", "ind-datasets")
MIB = 1 << 20


def case_dirs(corpus: Path, slices: Sequence[str]) -> Iterator[tuple[str, Path]]:
    """Every case directory of the slices, in order, with the name of its slice."""
    for slice_name in slices:
        for case_dir in sorted(p.parent for p in (corpus / slice_name).glob("*/manifest.json")):
            yield slice_name, case_dir


def strided(array: np.ndarray) -> np.ndarray:
    """The same matrix as every other row and column of a larger one: not contiguous."""
    wide = np.zeros((2 * array.shape[0], 2 * array.shape[1]), order="F")
    wide[::2, ::2] = array
    view = wide[::2, ::2]
    assert not view.flags.f_contiguous and not view.flags.c_contiguous
    return view


def mapped(scratch: Path, order: str):
    def transform(name: str, array: np.ndarray) -> np.ndarray:
        path = scratch / f"{name}-{order}.npy"
        np.save(path, np.asarray(array, order=order))
        view = np.load(path, mmap_mode="r")
        assert isinstance(view, np.memmap) and not view.flags.writeable
        return view

    return transform


def layout_cases(corpus: Path) -> list[dict]:
    """Every layout of every fit case of the slices, against the oracle."""
    results = []
    with tempfile.TemporaryDirectory(prefix="susie-layouts-") as scratch:
        layouts = {
            "fortran": lambda _, a: np.asfortranarray(a),
            "c": lambda _, a: np.ascontiguousarray(a),
            "strided": lambda _, a: strided(a),
            "memmap-fortran": mapped(Path(scratch), "F"),
            "memmap-c": mapped(Path(scratch), "C"),
        }
        for layout, transform in layouts.items():
            cases = matched = 0
            failed = []
            handled: Counter[str] = Counter()
            for slice_name, case_dir in case_dirs(corpus, SLICES):
                try:
                    report = parity.run_case(case_dir, transform=transform)
                except parity.NotExposed:
                    continue
                cases += 1
                matched += report["passed"]
                if not report["passed"]:
                    failed.append(f"{slice_name}/{parity._describe(report)}")
                for name, how in _fit.last_handled().items():
                    handled[f"{name}:{how}"] += 1
            results.append(
                {
                    "layout": layout,
                    "cases": cases,
                    "matched": matched,
                    "failed": failed,
                    "handled": dict(sorted(handled.items())),
                }
            )
            print(f"{layout}: {matched} of {cases} cases match the oracle, read as {dict(handled)}")
    return results


def float32_cases(corpus: Path) -> dict:
    """A float32 `R`, `XtX` or `X` against the fit of the same values as float64."""
    cases = matched = 0
    failed = []
    for slice_name, case_dir in case_dirs(corpus, SLICES):
        manifest = json.loads((case_dir / "manifest.json").read_text())
        fits = []
        for widen in (False, True):

            def narrow(_: str, a: np.ndarray, widen: bool = widen) -> np.ndarray:
                a32 = a.astype(np.float32)
                return np.asfortranarray(a32.astype(np.float64)) if widen else a32

            try:
                arguments = parity._arguments(manifest, case_dir, narrow)
            except parity.NotExposed:
                break
            entry = parity._ENTRIES[manifest["call"].split("(")[0]]
            try:
                fits.append(digest(entry(**arguments, seed=manifest["seed"])))
            except (ValueError, NotImplementedError) as error:
                fits.append(f"{type(error).__name__}: {error}")
        if len(fits) < 2:
            continue
        cases += 1
        if fits[0] == fits[1]:
            matched += 1
        else:
            failed.append(f"{slice_name}/{case_dir.name}")
    print(f"float32: {matched} of {cases} cases have the bits of the widened float64 fit")
    return {"layout": "float32", "cases": cases, "matched": matched, "failed": failed}


def digest(fit: susie_rs.SusieFit) -> tuple:
    """Every number of a fit, by bit pattern."""
    parts = []
    for field in ("alpha", "mu", "mu2", "V", "KL", "lbf", "lbf_variable", "pi", "elbo", "pip",
                  "Xr", "XtXr", "fitted", "X_column_scale_factors", "z"):  # fmt: skip
        value = getattr(fit, field)
        parts.append(None if value is None else np.asarray(value).tobytes(order="F"))
    parts.append(np.array([fit.sigma2, fit.intercept]).tobytes())
    parts.append((fit.niter, fit.converged, fit.null_index, fit.sets.names))
    parts.append(tuple(cs.tobytes() for cs in fit.sets.cs or ()))
    return tuple(parts)


# --- memory -------------------------------------------------------------------------------------


def rss_anon_kb() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1])
    raise RuntimeError("no RssAnon in /proc/self/status")


def probe(dump: Path, scenario: str) -> dict:
    """Fit once and report the rise in private memory over the state just before the fit."""
    z = np.fromfile(dump / "z.f64", dtype="<f8")
    n = int((dump / "n.txt").read_text())
    p = z.size
    path = dump / "R.f64"
    if scenario == "memmap-fortran":
        R = np.memmap(path, dtype="<f8", mode="r", shape=(p, p), order="F")
    elif scenario == "memmap-c":
        # The oracle's cor(X) is bitwise symmetric, so the same bytes read row-major are R too.
        R = np.memmap(path, dtype="<f8", mode="r", shape=(p, p), order="C")
    elif scenario == "in-memory-c":
        R = np.ascontiguousarray(np.fromfile(path, dtype="<f8").reshape((p, p), order="F"))
    elif scenario == "copy-control":
        # One entry moved by one ulp makes the row-major matrix differ from its transpose, so
        # the package must copy it into column-major order.
        with tempfile.NamedTemporaryFile(dir=dump, suffix=".f64", delete=False) as scratch:
            scratch.write(path.read_bytes())
        R = np.memmap(scratch.name, dtype="<f8", mode="r+", shape=(p, p), order="C")
        R[2, 5] = np.nextafter(R[2, 5], 1.0)
        R.flush()
        R = np.memmap(scratch.name, dtype="<f8", mode="r", shape=(p, p), order="C")
    elif scenario == "memmap-float32":
        with tempfile.NamedTemporaryFile(dir=dump, suffix=".f32", delete=False) as scratch:
            np.memmap(path, dtype="<f8", mode="r").astype(np.float32).tofile(scratch)
        R = np.memmap(scratch.name, dtype="<f4", mode="r", shape=(p, p), order="F")
    else:
        raise ValueError(f"unknown scenario {scenario}")

    before = rss_anon_kb()
    peak = before
    done = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not done.wait(0.002):
            peak = max(peak, rss_anon_kb())

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        with np.errstate(all="ignore"):
            fit = susie_rs.susie_rss(z, R, n, L=10, seed=1)
    finally:
        done.set()
        sampler.join()
    return {
        "scenario": scenario,
        "p": p,
        "matrix_mib": round(p * p * 8 / MIB, 1),
        "read_as": _fit.last_handled()["R"],
        "rss_anon_before_mib": round(before / 1024, 1),
        "rss_anon_rise_mib": round((peak - before) / 1024, 1),
        "niter": fit.niter,
        "final_elbo": float(fit.elbo[-1]).hex(),
    }


def memory(dump: Path) -> dict:
    scenarios = ("memmap-fortran", "memmap-c", "in-memory-c", "copy-control", "memmap-float32")
    probes = []
    for scenario in scenarios:
        out = subprocess.run(
            [sys.executable, __file__, "--probe", str(dump), scenario],
            check=False,
            capture_output=True,
            text=True,
        )
        if out.returncode != 0:
            raise RuntimeError(f"memory probe {scenario} failed:\n{out.stderr}")
        probes.append(json.loads(out.stdout))
        print(f"memory {scenario}: {probes[-1]}")
    for scratch in (*dump.glob("tmp*.f64"), *dump.glob("tmp*.f32")):
        scratch.unlink()
    by = {p["scenario"]: p for p in probes}
    matrix = by["memmap-fortran"]["matrix_mib"]
    borrowed = by["memmap-fortran"]["rss_anon_rise_mib"]
    # A copy would add a whole matrix. Half a matrix separates the two cleanly.
    no_copy = all(
        by[s]["rss_anon_rise_mib"] < borrowed + matrix / 2 for s in ("memmap-c", "in-memory-c")
    )
    control = by["copy-control"]["rss_anon_rise_mib"] > borrowed + matrix / 2
    same_fit = (
        len({(p["niter"], p["final_elbo"]) for p in probes if p["scenario"] != "memmap-float32"})
        == 1
    )
    return {
        "probes": probes,
        "rule": "a C-ordered or memory-mapped R adds less private memory than the borrowed "
        "Fortran-ordered R plus half a matrix; the copied control adds more",
        "no_copy": no_copy,
        "control_copies": control,
        "same_fit": same_fit,
        "pass": no_copy and control and same_fit,
    }


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--probe":
        print(json.dumps(probe(Path(sys.argv[2]), sys.argv[3])))
        return 0
    parser = argparse.ArgumentParser(description="Array layouts and peak memory parity check.")
    parser.add_argument(
        "--perf-dir",
        type=Path,
        default=Path("/lanes-py/perf/sim5000"),
        help="directory holding sim5000 R.f64, z.f64 and n.txt",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="skip the Linux /proc/self/status RssAnon memory probe",
    )
    parser.add_argument("corpus", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    layouts = [*layout_cases(args.corpus), float32_cases(args.corpus)]
    layouts_ok = all(r["matched"] == r["cases"] and r["cases"] > 0 for r in layouts)
    if args.no_memory or not Path("/proc/self/status").exists():
        mem = {"skipped": "RssAnon memory probe requires Linux /proc/self/status", "pass": True}
    else:
        mem = memory(args.perf_dir)
    ok = layouts_ok and mem["pass"]
    report = {"layouts": layouts, "memory": mem, "pass": ok}
    (args.report_dir / "layouts.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
