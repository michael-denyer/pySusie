"""One round of PR9l's perf probe on the Python side: `susie(X[:, :300], y, L=10,
unmappable_effects="ash", max_iter=30)` from the installed wheel on the oracle's dump of
unmappable_data. As `oracle/m3/perf-ash.R` does, it times one fit after one untimed fit.

    python perf-ash.py susie <dump-dir>
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs

dump = Path(sys.argv[2])
rows, cols = (int(line) for line in (dump / "dims.txt").read_text().split())
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)
X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((rows, cols), order="F")
y = np.fromfile(dump / "y.f64", dtype="<f8")


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie(X, y, L=10, unmappable_effects="ash", max_iter=30)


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
