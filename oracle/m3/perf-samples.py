"""One round of PR9b's perf probe on the Python side: `susie_get_posterior_samples(fit, 1000,
seed=1)` from the installed wheel, on a fit of N3finemapping with `L=10`, timed after one untimed
call, as `oracle/m3/perf-samples.R` times the oracle.

    python perf-samples.py <dump-dir>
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
n = int((dump / "n.txt").read_text())
y = np.fromfile(dump / "y.f64", dtype="<f8")
X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((n, -1), order="F")
logging.getLogger("pysusie").setLevel(logging.WARNING)
warnings.simplefilter("ignore", pysusie.SusieWarning)
fit = pysusie.susie(X, y, L=10)


def draw() -> pysusie.PosteriorSamples:
    return pysusie.susie_get_posterior_samples(fit, 1000, seed=1)


elapsed, samples = time_after_warmup(draw)
peak = peak_kb()
report(
    f"{elapsed:.4f}",
    peak,
    nonzero=int(np.count_nonzero(samples.b)),
    largest=float(np.abs(samples.b).max()),
)
