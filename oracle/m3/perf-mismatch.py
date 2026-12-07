"""One round of PR9e's perf probe on the Python side: `susie_rss(z, R, n, R_finite=B,
R_mismatch="eb_mix", track_fit=True, control=susie_rss_control(mixture_reference_p=1e-6))` from
the installed wheel on the oracle's dump of the ld_mismatch region. As `oracle/m3/perf-mismatch.R`
does, it times 20 fits after one untimed fit and prints their mean.

    python perf-mismatch.py <dump-dir>
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs

FITS = 20
dump = Path(sys.argv[1])
n, b = (float(line) for line in (dump / "n-B.txt").read_text().split())
z = np.fromfile(dump / "z.f64", dtype="<f8")
R = np.fromfile(dump / "R.f64", dtype="<f8").reshape((z.size, z.size), order="F")
control = susie_rs.susie_rss_control(mixture_reference_p=1e-6)
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie_rss(
        z, R, n, R_finite=b, R_mismatch="eb_mix", track_fit=True, control=control
    )


fit_once()
start = time.perf_counter()
for _ in range(FITS):
    fit = fit_once()
elapsed = (time.perf_counter() - start) / FITS
status = Path("/proc/self/status").read_text().splitlines()
peak_kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
print(f"python_seconds {elapsed:.5f}")
print(f"python_niter {fit.niter}")
print(f"python_elbo {float(fit.elbo[-1])!r}")
print(f"python_peak_kb {peak_kb}")
