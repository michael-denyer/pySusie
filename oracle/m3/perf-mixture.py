"""One round of PR9c's perf probe on the Python side: `susie(X, y, L=10,
prior_variance_grid=grid)` from the installed wheel, timed after one untimed fit, as
`oracle/m3/perf-mixture.R` times the oracle. The grid is the oracle's own, read from its dump.

    python perf-mixture.py <dump-dir>
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs

dump = Path(sys.argv[1])
n = int((dump / "n.txt").read_text())
y = np.fromfile(dump / "y.f64", dtype="<f8")
X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((n, -1), order="F")
grid = np.fromfile(dump / "grid.f64", dtype="<f8")
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie(X, y, L=10, prior_variance_grid=grid)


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
