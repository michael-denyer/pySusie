"""One round of PR6's perf probe on the Python side: `susie_rss(z, R, n, L = 10)` from the
installed wheel, timed after one untimed fit, as `oracle/sumstats/perf.R` times the oracle and
the `sumstats` bench times the Rust core.

    python perf.py <dump-dir>

<dump-dir> holds the `R.f64`, `z.f64` and `n.txt` that `oracle/sumstats/perf.R <dataset>
<dump-dir>` wrote. `R` is read into memory as a Fortran-ordered float64 array, which the
package borrows, so the timed call covers the argument handling, the fit and the conversion of
the result, and nothing else. Prints the wall time, the iteration count and final ELBO (so the
caller can check every side did the same work) and the process's peak resident memory.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

import pysusie
from pysusie import _fit

sys.path.append(str(Path(__file__).resolve().parents[1] / "lib"))
from perf_timing import report_fit, time_after_warmup

dump = Path(sys.argv[1])
z = np.fromfile(dump / "z.f64", dtype="<f8")
n = int((dump / "n.txt").read_text())
R = np.fromfile(dump / "R.f64", dtype="<f8").reshape((z.size, z.size), order="F")
logging.getLogger("pysusie").setLevel(logging.WARNING)


def fit_once() -> pysusie.SusieFit:
    return pysusie.susie_rss(z, R, n, L=10, seed=1)


elapsed, fit = time_after_warmup(fit_once)
assert _fit.last_handled() == {"R": "borrowed"}
report_fit(f"{elapsed:.4f}", fit)
