"""One round of PR8's perf probe on the Python side: `susie_rss_lambda(z, R, n,
lambda_="estimate", L=10)` from the installed wheel, timed after one untimed fit, and the
eigendecomposition of `R` alone, as `oracle/m2b/perf.R` times the oracle.

    python perf.py <dump-dir>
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
z = np.fromfile(dump / "z.f64", dtype="<f8")
n = int((dump / "n.txt").read_text())
R = np.fromfile(dump / "R.f64", dtype="<f8").reshape((z.size, z.size), order="F")
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie_rss_lambda(z, R, n, lambda_="estimate", L=10)


fit_once()
start = time.perf_counter()
fit = fit_once()
elapsed = time.perf_counter() - start
start = time.perf_counter()
eigen = susie_rs.LD(R).eigen
eigen_elapsed = time.perf_counter() - start
status = Path("/proc/self/status").read_text().splitlines()
peak_kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
print(f"python_seconds {elapsed:.4f}")
print(f"python_eigen_seconds {eigen_elapsed:.4f}")
print(f"python_niter {fit.niter}")
print(f"python_elbo {float(fit.elbo[-1])!r}")
print(f"python_peak_kb {peak_kb}")
