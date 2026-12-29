"""One round of PR9i's perf probe on the Python side: `susie(X, y, L=10,
unmappable_effects="inf")` or `susie_ss(XtX, Xty, yty, n, L=10, unmappable_effects="inf")` from
the installed wheel on the oracle's dump of N3finemapping. As `oracle/m3/perf-inf.R` does, it
times one fit after one untimed fit.

    python perf-inf.py susie|susie_ss <dump-dir>
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np

import pysusie

sys.path.append(str(Path(__file__).resolve().parents[1] / "lib"))
from perf_timing import report_fit, time_after_warmup

call, dump = sys.argv[1], Path(sys.argv[2])
rows, cols = (int(line) for line in (dump / "dims.txt").read_text().split())
yty, n = (float(line) for line in (dump / "scalars.txt").read_text().split())
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)
if call == "susie":
    X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((rows, cols), order="F")
    y = np.fromfile(dump / "y.f64", dtype="<f8")

    def fit_once() -> pysusie.SusieFit:
        return pysusie.susie(X, y, L=10, unmappable_effects="inf")

else:
    XtX = np.fromfile(dump / "XtX.f64", dtype="<f8").reshape((cols, cols), order="F")
    Xty = np.fromfile(dump / "Xty.f64", dtype="<f8")

    def fit_once() -> pysusie.SusieFit:
        return pysusie.susie_ss(XtX, Xty, yty, n, L=10, unmappable_effects="inf")


elapsed, fit = time_after_warmup(fit_once)
report_fit(f"{elapsed:.4f}", fit)
