"""One round of PR9h's perf probe on the Python side: `susie_rss_lambda(z, X=X, n=574, L=10,
lambda_="estimate")` from the installed wheel on the oracle's dump of N3finemapping. As
`oracle/m3/perf-lambda-x.R` does, it times one fit after one untimed fit.

    python perf-lambda-x.py <dump-dir>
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
rows, cols, n = (int(line) for line in (dump / "dims.txt").read_text().split())
z = np.fromfile(dump / "z.f64", dtype="<f8")
X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((rows, cols), order="F")
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)


def fit_once() -> pysusie.SusieFit:
    return pysusie.susie_rss_lambda(z, X=X, n=n, L=10, lambda_="estimate")


elapsed, fit = time_after_warmup(fit_once)
report_fit(f"{elapsed:.4f}", fit)
