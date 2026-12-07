"""Checks the negative control of oracle/python/lanes.sh.

    python check-control.py control.json

The control reran slices with one bit of every fit's `alpha` flipped. It holds when no case
matched and every case failed on `output/alpha` alone. The slices it runs hold no case whose
golden output is an R error; such a case has no `alpha`, and the flip stops the run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(path: str) -> int:
    report = json.loads(Path(path).read_text())
    if report["flip_bit"] != "alpha":
        print("the report is not a flipped-alpha run")
        return 1
    bad = []
    caught = 0
    for summary in report["slices"]:
        if summary["matched"] or summary["refused"] or summary["not_exposed"]:
            bad.append(f"{summary['slice']}: a case matched or did not run")
        for line in summary["failed"]:
            if line.endswith("fields: output/alpha (1)"):
                caught += 1
            else:
                bad.append(f"{summary['slice']}: {line}")
    print(f"flipped bit caught in {caught} cases, {len(bad)} unexpected")
    for line in bad:
        print(f"  {line}")
    return 1 if bad or not caught else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
