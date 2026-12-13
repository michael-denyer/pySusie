"""The negative control of the Python lanes from PR8 on: one flipped bit must fail every case.

    python control.py [--allow-empty-slices] <corpus-dir> <report.json> [slice ...]

For each case of each slice, the milestone 2b slices by default, one bit of one double of the
package's output is flipped before the comparison: `alpha` of a fit, `values` of a
decomposition, `condmean` of a kriging table, the value of `estimate_s_rss` or of a getter
(the draws of `susie_get_posterior_samples`, a correlation), or the `coverage` of a table of
credible sets, `beta` of a `mr.ash` or `mr.ash.rss` fit, `phi` of its full posterior, `vars` of a
`summary.susie` table, the first double of a `susie_post_outcome_configuration` table or of its
summary, or `betahat`, `Bhat` or `XtX` of the univariate and sufficient-statistics helpers. The
control holds when every such case fails on that field. A case whose golden
output has no double, such as an R error or an NA, is counted as skipped, and so is one the
package does not expose.
By default each slice must catch at least one flip. --allow-empty-slices permits fully skipped
slices, but still requires at least one caught flip overall and no unexpected case. A slice with
no cases fails either way. The previous report is cleared before evaluating cases.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import susie_parity as parity
from susie_parity.inventory import checked_cases, publish

SLICES = ("eigen-gate", "rss-lambda", "diagnostics", "mismatch")
FIELDS = (
    "alpha",
    "values",
    "condmean",
    "value",
    "coverage",
    "beta",
    "phi",
    "susiex",
    "coloc_pairwise",
    "summary",
    "vars",
    "betahat",
    "Bhat",
    "XtX",
)


def field_of(output: dict) -> str | None:
    """The field to flip in a case with this golden output, or None when it has no double."""
    if output.get("kind") == "f64" and 0 not in output["shape"]:
        return "value"
    fields = dict(zip(output.get("names") or [], output.get("items") or [], strict=False))
    # A table of credible sets with no set has a NULL coverage, and a SuSiEx result with no
    # tuple an empty list.
    return next((f for f in FIELDS if flippable(fields.get(f))), None)


def flippable(node: dict | None) -> bool:
    """Whether `parity._flip_bit` finds a double to flip in this field: the field itself, or the
    first double or list of a list, followed down, holding at least one value."""
    while node is not None and node.get("kind") == "list":
        node = next((i for i in node["items"] if i.get("kind") in ("f64", "list")), None)
    return node is not None and node.get("kind") == "f64" and 0 not in node["shape"]


def run_slice(slice_dir: Path) -> dict:
    summary = {"slice": slice_dir.name, "cases": 0, "caught": 0, "skipped": [], "bad": []}
    summary["inventory"], cases = checked_cases(slice_dir)
    for case_dir in cases:
        manifest_path = case_dir / "manifest.json"
        summary["cases"] += 1
        field = field_of(json.loads(manifest_path.read_text())["output"])
        if field is None:
            summary["skipped"].append(case_dir.name)
            continue
        try:
            report = parity.run_case(case_dir, flip_bit=field)
        except parity.NotExposed:
            summary["skipped"].append(case_dir.name)
            continue
        failed = [f["path"] for f in report.get("fields", [])]
        # The flipped double is the output itself, the field, or a leaf inside the field.
        path = f"output/{field}"
        hit = any(
            f == path or f.startswith(path + "/") or (field == "value" and f == "output")
            for f in failed
        )
        if "refused" in report:
            summary["bad"].append(f"{case_dir.name}: {report['refused']}")
        elif "writer" in report:
            summary["bad"].append(f"{case_dir.name}: {report['writer']}")
        elif not report["passed"] and hit:
            summary["caught"] += 1
        else:
            summary["bad"].append(f"{case_dir.name}: flipped {field}, failing fields {failed}")
    return summary


def main(corpus: str, report: str, *slices: str, allow_empty_slices: bool = False) -> int:
    # A failed rerun must not leave an earlier verdict available to its caller.
    Path(report).unlink(missing_ok=True)
    summaries = [run_slice(Path(corpus) / s) for s in (slices or SLICES)]
    publish(Path(report), {"slices": summaries})
    ok = True
    for s in summaries:
        print(
            f"{s['slice']}: flipped bit caught in {s['caught']} of {s['cases']} cases, "
            f"{len(s['skipped'])} cases with no number or not exposed skipped, "
            f"{len(s['bad'])} unexpected"
        )
        for line in s["bad"]:
            print(f"  {line}")
        ok = ok and not s["bad"] and s["cases"] > 0 and (allow_empty_slices or s["caught"] > 0)
    ok = ok and any(s["caught"] > 0 for s in summaries)
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-empty-slices",
        action="store_true",
        help="allow slices with no flippable output, provided another slice catches a flip",
    )
    parser.add_argument("corpus")
    parser.add_argument("report")
    parser.add_argument("slices", nargs="*")
    args = parser.parse_args()
    sys.exit(
        main(args.corpus, args.report, *args.slices, allow_empty_slices=args.allow_empty_slices)
    )
