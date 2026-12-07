"""One round of PR9j's perf probe on the Python side: the rss_mismatch vignette's multi-panel call
`susie_rss(z, R=[R1, R2], n=n)` from the installed wheel on the oracle's dump. As
`oracle/m3/perf-panels.R` does, it times one fit after one untimed fit.

    python perf-panels.py <dump-dir>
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
p, k = (int(line) for line in (dump / "dims.txt").read_text().split())
n = float((dump / "n.txt").read_text())
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)
z = np.fromfile(dump / "z.f64", dtype="<f8")
panels = [
    np.fromfile(dump / f"R{i + 1}.f64", dtype="<f8").reshape((p, p), order="F") for i in range(k)
]


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie_rss(z, panels, n)


fit_once()
start = time.perf_counter()
fit = fit_once()
elapsed = time.perf_counter() - start
status = Path("/proc/self/status").read_text().splitlines()
peak_kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
print(f"python_seconds {elapsed:.4f}")
print(f"python_niter {fit.niter}")
print(f"python_elbo {float(fit.elbo[-1])!r}")
print(f"python_omega {float(fit.omega_weights[0])!r}")
print(f"python_peak_kb {peak_kb}")
