"""What the Python sides of the perf probes share: timing the call after a warm-up, reading the
process's peak memory, and printing the lines that `perf-common.sh` and `perf-compare.py` parse.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def time_after_warmup(call: Callable[[], T]) -> tuple[float, T]:
    """Run `call` once untimed, then once timed, as the oracle's scripts do.

    Returns:
        The seconds and the result of the timed run.
    """
    call()
    start = time.perf_counter()
    result = call()
    elapsed = time.perf_counter() - start
    return elapsed, result


def mean_time_after_warmup(call: Callable[[], T], repeats: int) -> tuple[float, T]:
    """Run `call` once untimed, then `repeats` times in a row under one timer.

    Returns:
        The mean seconds of a timed run, and the result of the last.

    Raises:
        ValueError: If `repeats` is below 1.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    call()
    start = time.perf_counter()
    for _ in range(repeats):
        result = call()
    elapsed = time.perf_counter() - start
    return elapsed / repeats, result


def peak_kb() -> int | str:
    """Return the process's peak resident kB so far, or "NA" where there is no /proc.

    On macOS, `oracle/macos/perf.sh` puts the peak from /usr/bin/time in place of the NA.
    """
    proc = Path("/proc/self/status")
    status = proc.read_text().splitlines() if proc.exists() else []
    return next((int(line.split()[1]) for line in status if line.startswith("VmHWM:")), "NA")


def report(seconds: str, peak: int | str, **fields: object) -> None:
    """Print one `python_<name> <value>` line each for the seconds, `fields` in order and the peak.

    Read `peak` before computing `fields`, so that their temporaries stay out of it.
    """
    print(f"python_seconds {seconds}")
    for name, value in fields.items():
        print(f"python_{name} {value}")
    print(f"python_peak_kb {peak}")


def report_fit(seconds: str, fit: Any) -> None:
    """Report a SuSiE fit by its iteration count and final ELBO."""
    peak = peak_kb()
    report(seconds, peak, niter=fit.niter, elbo=float(fit.elbo[-1]))
