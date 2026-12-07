"""One round of PR9k's perf probe on the Python side: `mr_ash(X, y)` or `mr_ash_rss(...)` from
the installed wheel on the oracle's dump of N3finemapping, timed after one untimed fit, as
`oracle/m3/perf-mrash.R` times the oracle.

    python perf-mrash.py mr.ash|mr.ash.rss <dump-dir>
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

import susie_rs

which, dump = sys.argv[1], Path(sys.argv[2])
n = int((dump / "n.txt").read_text())


def read(name: str) -> np.ndarray:
    return np.fromfile(dump / f"{name}.f64", dtype="<f8")


X = read("X").reshape((n, -1), order="F")
y = read("y")
warnings.simplefilter("ignore", susie_rs.SusieWarning)
if which == "mr.ash":

    def fit_once():
        return susie_rs.mr_ash(X, y, verbose=False)

else:
    bhat, shat, var_y = read("bhat"), read("shat"), float(read("var_y")[0])
    R = read("R").reshape((bhat.size, -1), order="F")
    s0 = (2 ** (np.arange(25) / 25) - 1) ** 2 * n / (n - 1)

    def fit_once():
        return susie_rs.mr_ash_rss(
            bhat, shat, R, var_y, n, s0, np.full(25, 1 / 25), tol=1e-4, max_iter=1000
        )


fit_once()
start = time.perf_counter()
fit = fit_once()
elapsed = time.perf_counter() - start
status = Path("/proc/self/status").read_text().splitlines()
peak_kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
print(f"python_seconds {elapsed:.4f}")
print(f"python_niter {fit.iter}")
print(f"python_objective {float(fit.varobj[-1])!r}")
print(f"python_peak_kb {peak_kb}")
