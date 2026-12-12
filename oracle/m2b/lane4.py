"""PR8's lane 4 statement: the flipped allele of SummaryConsistency is the only variable flagged.

    python lane4.py <corpus-dir> <report.json>

For `diagnostics/k-sc-flip` and `diagnostics/k-sc1k-flip` this reads `flip_id` from the shipped
data with the oracle's R, runs `kriging_rss` from the installed package on the case's inputs,
and requires that the variables with `logLR > 2` and `|z| > 2` are exactly that one, both in
the package's table and in the oracle's golden table. `k-sc-clean`, the same data with the
allele flipped back, must flag nothing.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import pysusie
import susie_parity as parity

DATASETS = {"k-sc-flip": "SummaryConsistency", "k-sc1k-flip": "SummaryConsistency1k"}
R_FLIP_ID = """
suppressPackageStartupMessages(library(susieR))
name <- commandArgs(trailingOnly = TRUE)[1]
if (name == "SummaryConsistency") {
  data(SummaryConsistency, package = "susieR")
  d <- SummaryConsistency
} else {
  e <- new.env()
  load(file.path("/opt/susieR-src/inst/datafiles", paste0(name, ".RData")), envir = e)
  d <- get(ls(e), envir = e)
}
cat(d$flip_id)
"""


def flip_id(dataset: str) -> int:
    """The shipped data's `flip_id`, counted from zero."""
    out = subprocess.run(
        ["Rscript", "--vanilla", "-e", R_FLIP_ID, dataset],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(out.stdout.strip()) - 1


def golden_flags(case_dir: Path) -> list[int]:
    """The variables the oracle's own table flags."""
    output = json.loads((case_dir / "manifest.json").read_text())["output"]
    columns = dict(zip(output["names"], output["items"], strict=True))
    z, loglr = (np.fromfile(case_dir / columns[c]["file"], dtype="<f8") for c in ("z", "logLR"))
    return np.flatnonzero((loglr > 2) & (np.abs(z) > 2)).tolist()


def package_flags(case_dir: Path) -> list[int]:
    manifest = json.loads((case_dir / "manifest.json").read_text())
    arguments = parity._arguments(manifest, case_dir, None)
    return pysusie.kriging_rss(**arguments, seed=manifest["seed"]).outliers.tolist()


def main(corpus: str, report: str) -> int:
    slice_dir = Path(corpus) / "diagnostics"
    rows = []
    for case, dataset in DATASETS.items():
        expected = [flip_id(dataset)]
        row = {
            "case": case,
            "dataset": dataset,
            "flip_id_zero_based": expected[0],
            "package_flagged": package_flags(slice_dir / case),
            "oracle_flagged": golden_flags(slice_dir / case),
        }
        row["passed"] = row["package_flagged"] == expected == row["oracle_flagged"]
        rows.append(row)
    clean = {
        "case": "k-sc-clean",
        "package_flagged": package_flags(slice_dir / "k-sc-clean"),
        "oracle_flagged": golden_flags(slice_dir / "k-sc-clean"),
    }
    clean["passed"] = clean["package_flagged"] == [] == clean["oracle_flagged"]
    rows.append(clean)
    Path(report).write_text(json.dumps({"cases": rows}, indent=2) + "\n")
    for row in rows:
        print(row)
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
