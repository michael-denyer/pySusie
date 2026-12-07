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
import time
from pathlib import Path

import numpy as np

import susie_rs
from susie_rs import _fit

dump = Path(sys.argv[1])
z = np.fromfile(dump / "z.f64", dtype="<f8")
n = int((dump / "n.txt").read_text())
R = np.fromfile(dump / "R.f64", dtype="<f8").reshape((z.size, z.size), order="F")
logging.getLogger("susie_rs").setLevel(logging.WARNING)


def fit_once() -> susie_rs.SusieFit:
    return susie_rs.susie_rss(z, R, n, L=10, seed=1)


fit_once()
start = time.perf_counter()
fit = fit_once()
elapsed = time.perf_counter() - start
assert _fit.last_handled() == {"R": "borrowed"}
# Linux only; on macOS oracle/macos/perf.sh reads the peak from /usr/bin/time instead.
proc = Path("/proc/self/status")
status = proc.read_text().splitlines() if proc.exists() else []
peak_kb = next((int(line.split()[1]) for line in status if line.startswith("VmHWM:")), "NA")
print(f"python_seconds {elapsed:.4f}")
print(f"python_niter {fit.niter}")
print(f"python_elbo {float(fit.elbo[-1])!r}")
print(f"python_peak_kb {peak_kb}")
