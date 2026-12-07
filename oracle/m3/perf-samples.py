"""One round of PR9b's perf probe on the Python side: `susie_get_posterior_samples(fit, 1000,
seed=1)` from the installed wheel, on a fit of N3finemapping with `L=10`, timed after one untimed
call, as `oracle/m3/perf-samples.R` times the oracle.

    python perf-samples.py <dump-dir>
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
n = int((dump / "n.txt").read_text())
y = np.fromfile(dump / "y.f64", dtype="<f8")
X = np.fromfile(dump / "X.f64", dtype="<f8").reshape((n, -1), order="F")
logging.getLogger("susie_rs").setLevel(logging.WARNING)
warnings.simplefilter("ignore", susie_rs.SusieWarning)
fit = susie_rs.susie(X, y, L=10)


def draw() -> susie_rs.PosteriorSamples:
    return susie_rs.susie_get_posterior_samples(fit, 1000, seed=1)


draw()
start = time.perf_counter()
samples = draw()
elapsed = time.perf_counter() - start
status = Path("/proc/self/status").read_text().splitlines()
peak_kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
print(f"python_seconds {elapsed:.4f}")
print(f"python_nonzero {int(np.count_nonzero(samples.b))}")
print(f"python_largest {float(np.abs(samples.b).max())!r}")
print(f"python_peak_kb {peak_kb}")
