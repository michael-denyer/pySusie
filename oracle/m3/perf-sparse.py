"""One round of PR9g's perf probe on the Python side: ``susie(X, y)`` from the installed wheel
on the oracle's sparse matrix, read as a CSC matrix in place, or on its dense copy for the
port's dense route. Timed after one untimed fit, as ``oracle/m3/perf-sparse.R`` times the
oracle.

    python perf-sparse.py <dump-dir> sparse|dense
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs
from susie_parity.sparse import DuckSparse

dump, route = Path(sys.argv[1]), sys.argv[2]
n, p = (int(v) for v in (dump / "dim.txt").read_text().split())
indptr = np.fromfile(dump / "p.i32", dtype="<i4").astype(np.int64)
indices = np.fromfile(dump / "i.i32", dtype="<i4")
data = np.fromfile(dump / "x.f64", dtype="<f8")
y = np.fromfile(dump / "y.f64", dtype="<f8")
if route == "sparse":
    X = DuckSparse(indptr, indices, data, (n, p), "csc")
else:
    X = np.zeros((n, p), order="F")
    for j in range(p):
        X[indices[indptr[j] : indptr[j + 1]], j] = data[indptr[j] : indptr[j + 1]]
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)


def fit_once():
    return susie_rs.susie(X, y, seed=1)


fit_once()
start = time.perf_counter()
fit = fit_once()
elapsed = time.perf_counter() - start
status = Path("/proc/self/status").read_text().splitlines()
peak_kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
print(f"python_seconds {elapsed:.4f}")
print(f"python_niter {fit.niter}")
print(f"python_elbo {float(fit.elbo[-1])!r}")
print(f"python_peak_kb {peak_kb}")
