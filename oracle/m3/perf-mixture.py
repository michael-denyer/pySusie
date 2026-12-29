"""One round of PR9c's perf probe on the Python side: `susie(X, y, L=10,
prior_variance_grid=grid)` from the installed wheel, timed after one untimed fit, as
`oracle/m3/perf-mixture.R` times the oracle. The grid is the oracle's own, read from its dump.

    python perf-mixture.py <dump-dir>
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

dump = Path(sys.argv[1])
n = int((dump / "n.txt").read_text())
y = np.fromfile(dump / "y.f64", dtype="<f8")
X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((n, -1), order="F")
grid = np.fromfile(dump / "grid.f64", dtype="<f8")
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)


def fit_once() -> pysusie.SusieFit:
    return pysusie.susie(X, y, L=10, prior_variance_grid=grid)


elapsed, fit = time_after_warmup(fit_once)
report_fit(f"{elapsed:.4f}", fit)
