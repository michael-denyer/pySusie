"""One round of PR7's perf probe on the Python side: `susie_ss(XtX, Xty, yty, n, refine=True)`
from the installed wheel, timed after one untimed fit, as `oracle/m2a/perf.R` times the oracle
and the `refine` bench times the Rust core.

    python oracle/m2a/perf.py <dump-dir>
"""

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs

dump = Path(sys.argv[1])
xty = np.fromfile(dump / "Xty.f64", dtype="<f8")
xtx = np.fromfile(dump / "XtX.f64", dtype="<f8").reshape((xty.size, xty.size), order="F")
yty = float((dump / "yty.txt").read_text())
n = float((dump / "n.txt").read_text())
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie_ss(xtx, xty, yty, n, refine=True, seed=1)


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
