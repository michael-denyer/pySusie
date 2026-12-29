"""One round of PR7's perf probe on the Python side: `susie_ss(XtX, Xty, yty, n, refine=True)`
from the installed wheel, timed after one untimed fit, as `oracle/m2a/perf.R` times the oracle
and the `refine` bench times the Rust core.

    python oracle/m2a/perf.py <dump-dir>
"""

import logging
import sys
import warnings
from pathlib import Path

import numpy as np

import pysusie

sys.path.append(str(Path(__file__).resolve().parents[1] / "lib"))
from perf_timing import report_fit, time_after_warmup

dump = Path(sys.argv[1])
xty = np.fromfile(dump / "Xty.f64", dtype="<f8")
xtx = np.fromfile(dump / "XtX.f64", dtype="<f8").reshape((xty.size, xty.size), order="F")
yty = float((dump / "yty.txt").read_text())
n = float((dump / "n.txt").read_text())
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)


def fit_once() -> pysusie.SusieFit:
    return pysusie.susie_ss(xtx, xty, yty, n, refine=True, seed=1)


elapsed, fit = time_after_warmup(fit_once)
report_fit(f"{elapsed:.4f}", fit)
