"""Run the fits of oracle/probes/lambda-infl-nan-elbo.R on the port and print them as R does.

    .venv-wheel/bin/python oracle/probes/lambda-infl-nan-elbo.py out/lambda-infl-nan-elbo

The directory is the one the R probe writes. Each printed line matches a line of its r.txt, so
``diff`` of the two shows where the port's convergence_reason departs from susieR's.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

import susie_rs


def region_data(directory: Path, region: str) -> tuple:
    n, b, count = (directory / f"{region}-meta.txt").read_text().split()
    z = np.fromfile(directory / f"{region}-z.bin", dtype="<f8")
    p = z.size
    panels = [
        np.fromfile(directory / f"{region}-R{i + 1}.bin", dtype="<f8").reshape((p, p), order="F")
        for i in range(int(count))
    ]
    sizes = [float(x) for x in b.split(",")]
    return (
        z,
        panels[0] if len(panels) == 1 else panels,
        float(n),
        sizes[0] if len(sizes) == 1 else sizes,
    )


def main(directory: Path) -> None:
    for region in ("ser_fallback", "multi_panel"):
        z, R, n, B = region_data(directory, region)
        for mode in ("eb", "eb_mix"):
            for slot in (False, True):
                for method in ("elbo", "pip"):
                    for k in range(1, 9):
                        options = {
                            "R_finite": B,
                            "R_mismatch": mode,
                            "L": 2,
                            "max_iter": k,
                            "convergence_method": method,
                        }
                        if slot:
                            options["slot_prior"] = susie_rs.slot_prior_betabinom(
                                a_beta=1e308, b_beta=1e308
                            )
                        tag = f"{region} {mode} {str(slot).upper()} {method} {k}"
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            try:
                                fit = susie_rs.susie_rss(z, R, n, **options)
                            except (ValueError, NotImplementedError) as error:
                                print(tag, "ERROR", error)
                                continue
                        reason = fit.convergence_reason or "NULL"
                        print(tag, str(bool(fit.converged)).upper(), reason)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
