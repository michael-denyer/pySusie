"""One round of PR9f's perf probe on the Python side: fit both N3finemapping traits from the
oracle's dump with the installed wheel, call ``susie_post_outcome_configuration([t1, t2],
method="coloc_pairwise")`` once untimed, then time ``reps`` calls in a row, as
``oracle/m3/perf-outcome.R`` times the oracle.

    python perf-outcome.py <dump-dir> <reps>
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np

import pysusie

sys.path.append(str(Path(__file__).resolve().parents[1] / "lib"))
from perf_timing import mean_time_after_warmup, peak_kb, report

dump, reps = Path(sys.argv[1]), int(sys.argv[2])
n = int((dump / "n.txt").read_text())


def read(name: str) -> np.ndarray:
    return np.fromfile(dump / f"{name}.f64", dtype="<f8")


X = read("X").reshape((n, -1), order="F")
Y = read("Y").reshape((n, -1), order="F")
warnings.simplefilter("ignore", pysusie.SusieWarning)
t1 = pysusie.susie(X, Y[:, 0], L=10, seed=1)
t2 = pysusie.susie(X, Y[:, 1], L=10, seed=1)


def call_once() -> pysusie.OutcomeConfiguration:
    return pysusie.susie_post_outcome_configuration([t1, t2], method="coloc_pairwise")


elapsed, out = mean_time_after_warmup(call_once, reps)
peak = peak_kb()
table = out.coloc_pairwise
# R's sum() accumulates in long double and math.fsum rounds once; the caller compares the two
# sums to a relative 1e-12, to check that both sides computed the same table.
h4 = math.fsum(table.pp[:, 4].tolist())
report(f"{elapsed:.6f}", peak, rows=len(table), h4=h4)
