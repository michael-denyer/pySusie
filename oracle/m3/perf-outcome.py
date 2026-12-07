"""One round of PR9f's perf probe on the Python side: fit both N3finemapping traits from the
oracle's dump with the installed wheel, call ``susie_post_outcome_configuration([t1, t2],
method="coloc_pairwise")`` once untimed, then time ``reps`` calls in a row, as
``oracle/m3/perf-outcome.R`` times the oracle.

    python perf-outcome.py <dump-dir> <reps>
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs

dump, reps = Path(sys.argv[1]), int(sys.argv[2])
n = int((dump / "n.txt").read_text())


def read(name: str) -> np.ndarray:
    return np.fromfile(dump / f"{name}.f64", dtype="<f8")


X = read("X").reshape((n, -1), order="F")
Y = read("Y").reshape((n, -1), order="F")
warnings.simplefilter("ignore", susie_rs.SusieWarning)
t1 = susie_rs.susie(X, Y[:, 0], L=10, seed=1)
t2 = susie_rs.susie(X, Y[:, 1], L=10, seed=1)


def call_once() -> susie_rs.OutcomeConfiguration:
    return susie_rs.susie_post_outcome_configuration([t1, t2], method="coloc_pairwise")


call_once()
start = time.perf_counter()
for _ in range(reps):
    out = call_once()
elapsed = time.perf_counter() - start
status = Path("/proc/self/status").read_text().splitlines()
peak_kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
table = out.coloc_pairwise
print(f"python_seconds {elapsed / reps:.6f}")
print(f"python_rows {len(table)}")
# R's sum() accumulates in long double and math.fsum rounds once; the caller compares the two
# sums to a relative 1e-12, to check that both sides computed the same table.
print(f"python_h4 {math.fsum(table.pp[:, 4].tolist())!r}")
print(f"python_peak_kb {peak_kb}")
