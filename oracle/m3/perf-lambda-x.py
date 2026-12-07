"""One round of PR9h's perf probe on the Python side: `susie_rss_lambda(z, X=X, n=574, L=10,
lambda_="estimate")` from the installed wheel on the oracle's dump of N3finemapping. As
`oracle/m3/perf-lambda-x.R` does, it times one fit after one untimed fit.

    python perf-lambda-x.py <dump-dir>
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
rows, cols, n = (int(line) for line in (dump / "dims.txt").read_text().split())
z = np.fromfile(dump / "z.f64", dtype="<f8")
X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((rows, cols), order="F")
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie_rss_lambda(z, X=X, n=n, L=10, lambda_="estimate")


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
