"""One round of PR9i's perf probe on the Python side: `susie(X, y, L=10,
unmappable_effects="inf")` or `susie_ss(XtX, Xty, yty, n, L=10, unmappable_effects="inf")` from
the installed wheel on the oracle's dump of N3finemapping. As `oracle/m3/perf-inf.R` does, it
times one fit after one untimed fit.

    python perf-inf.py susie|susie_ss <dump-dir>
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs

call, dump = sys.argv[1], Path(sys.argv[2])
rows, cols = (int(line) for line in (dump / "dims.txt").read_text().split())
yty, n = (float(line) for line in (dump / "scalars.txt").read_text().split())
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)
if call == "susie":
    X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((rows, cols), order="F")
    y = np.fromfile(dump / "y.f64", dtype="<f8")

    def fit_once() -> susie_rs.SusieFit:
        return susie_rs.susie(X, y, L=10, unmappable_effects="inf")

else:
    XtX = np.fromfile(dump / "XtX.f64", dtype="<f8").reshape((cols, cols), order="F")
    Xty = np.fromfile(dump / "Xty.f64", dtype="<f8")

    def fit_once() -> susie_rs.SusieFit:
        return susie_rs.susie_ss(XtX, Xty, yty, n, L=10, unmappable_effects="inf")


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
