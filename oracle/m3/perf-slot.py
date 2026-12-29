"""One round of PR9d's perf probe on the Python side: `susie(X, y, L=10,
slot_prior=slot_prior_betabinom())` from the installed wheel, timed after one untimed fit, as
`oracle/m3/perf-slot.R` times the oracle, on the X and y of the oracle's dump.

    python perf-slot.py <dump-dir>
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
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)


def fit_once() -> pysusie.SusieFit:
    return pysusie.susie(X, y, L=10, slot_prior=pysusie.slot_prior_betabinom())


elapsed, fit = time_after_warmup(fit_once)
report_fit(f"{elapsed:.4f}", fit)
