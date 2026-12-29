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

import pysusie

sys.path.append(str(Path(__file__).resolve().parents[1] / "lib"))
from perf_timing import peak_kb, report, time_after_warmup

dump = Path(sys.argv[1])
z = np.fromfile(dump / "z.f64", dtype="<f8")
n = int((dump / "n.txt").read_text())
R = np.fromfile(dump / "R.f64", dtype="<f8").reshape((z.size, z.size), order="F")
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)


def fit_once() -> pysusie.SusieFit:
    return pysusie.susie_rss_lambda(z, R, n, lambda_="estimate", L=10)


elapsed, fit = time_after_warmup(fit_once)
start = time.perf_counter()
eigen = pysusie.LD(R).eigen
eigen_elapsed = time.perf_counter() - start
peak = peak_kb()
report(
    f"{elapsed:.4f}",
    peak,
    eigen_seconds=f"{eigen_elapsed:.4f}",
    niter=fit.niter,
    elbo=float(fit.elbo[-1]),
)
