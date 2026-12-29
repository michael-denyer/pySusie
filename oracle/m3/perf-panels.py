"""One round of PR9j's perf probe on the Python side: the rss_mismatch vignette's multi-panel call
`susie_rss(z, R=[R1, R2], n=n)` from the installed wheel on the oracle's dump. As
`oracle/m3/perf-panels.R` does, it times one fit after one untimed fit.

    python perf-panels.py <dump-dir>
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np

import pysusie

sys.path.append(str(Path(__file__).resolve().parents[1] / "lib"))
from perf_timing import peak_kb, report, time_after_warmup

dump = Path(sys.argv[1])
p, k = (int(line) for line in (dump / "dims.txt").read_text().split())
n = float((dump / "n.txt").read_text())
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)
z = np.fromfile(dump / "z.f64", dtype="<f8")
panels = [
    np.fromfile(dump / f"R{i + 1}.f64", dtype="<f8").reshape((p, p), order="F") for i in range(k)
]


def fit_once() -> pysusie.SusieFit:
    return pysusie.susie_rss(z, panels, n)


elapsed, fit = time_after_warmup(fit_once)
peak = peak_kb()
report(
    f"{elapsed:.4f}",
    peak,
    niter=fit.niter,
    elbo=float(fit.elbo[-1]),
    omega=float(fit.omega_weights[0]),
)
