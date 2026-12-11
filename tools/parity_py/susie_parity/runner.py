"""Case dispatch, slice aggregation, and CLI for :mod:`susie_parity`."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pysusie import _core
from pysusie._fit import (
    susie,
    susie_auto,
    susie_rss,
    susie_rss_lambda,
    susie_ser,
    susie_ss,
    susie_trendfilter,
)
from pysusie._marshal import _raw
from pysusie._slot_prior import slot_prior_betabinom, slot_prior_poisson
from pysusie._types import SusieFit
from pysusie._warnings import SusieWarning, record

from . import mrash as _mrash_parity
from . import sparse as _parity_sparse
from .fit import FitLayoutError, _fit_node, _init_coef_node, _plain_node, _ser_trace
from .getters import GETTER_FUNCTIONS, getter_output_node
from .golden import (
    NotExposed,
    Transform,
    _arguments,
    _error_node,
    _flip_bit,
    _slot_prior_node,
    _Writer,
)
from .outcome import OUTCOME_FUNCTIONS, outcome_output_node

_ENTRIES: dict[str, Callable[..., SusieFit]] = {
    "susie": susie,
    "susie_ss": susie_ss,
    "susie_rss": susie_rss,
    "susie_rss_lambda": susie_rss_lambda,
    "susie_ser": susie_ser,
    "susie_auto": susie_auto,
    "susie_trendfilter": susie_trendfilter,
    **_parity_sparse.ENTRIES,
}

_PLAIN = (
    "eigen",
    "estimate_s_rss",
    "univariate_regression",
    "calc_z",
    "compute_marginal_bhat_shat",
    "compute_suff_stat",
    "sparse_suff_stat_case",
    "susieR:::is_symmetric_matrix",
)

_SLOT_PRIORS = {
    "slot_prior_betabinom": slot_prior_betabinom,
    "slot_prior_poisson": slot_prior_poisson,
}

_R_ONLY_CALLS = {
    ".lm.fit",
    "Rfast::colVars",
    "backsolve",
    "beta",
    "chol",
    "chol and chol2inv errors",
    "chol2inv",
    "cov2cor",
    "digamma",
    "gamma",
    "lbeta",
    "lgamma",
    "matrixStats::logSumExp",
    "panel_stage1_case",
    "qnorm",
    "rbinom_draws",
    "rmultinom_draws",
    "rnorm_draws",
    "solve",
    "spearman_case",
    "susieR:::safe_cov2cor",
    "susieR:::sufficient_stats_constructor",
    "svd",
}

_NOT_EXPOSED = {
    **dict.fromkeys(
        _mrash_parity.KERNELS, "is susieR's compiled code, which only the Rust lane calls"
    ),
    **dict.fromkeys(
        _parity_sparse.KERNELS, "is the sparse gate's kernels, which only the Rust lane calls"
    ),
    **dict.fromkeys(_R_ONLY_CALLS, "has no Python implementation"),
}


@dataclass(frozen=True)
class CaseContext:
    writer: _Writer
    function: str
    manifest: Mapping[str, Any]
    case_dir: Path
    raw: Mapping[str, Any]
    transform: Transform | None = None


CaseHandler = Callable[[CaseContext], tuple[dict[str, Any], list[dict[str, Any]]]]


def _fit_handler(entry: Callable[..., SusieFit]) -> CaseHandler:
    def run(ctx: CaseContext) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        arguments = _arguments(ctx.manifest, ctx.case_dir, ctx.transform)
        fit = entry(**arguments, seed=ctx.manifest["seed"])
        output = _fit_node(ctx.writer, fit, ctx.raw)
        trace = _ser_trace(ctx.writer, ctx.raw["ser_trace"]) if ctx.manifest["trace"] else []
        return output, trace

    return run


def _plain_handler(ctx: CaseContext) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    arguments = _arguments(ctx.manifest, ctx.case_dir, ctx.transform)
    return _plain_node(ctx.writer, ctx.function, arguments), []


def _seeded_plain_handler(ctx: CaseContext) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A call with no fit that draws from R's stream, seeded as the oracle seeds it."""
    arguments = _arguments(ctx.manifest, ctx.case_dir, ctx.transform)
    arguments["seed"] = ctx.manifest["seed"]
    return _plain_node(ctx.writer, ctx.function, arguments), []


def _slot_prior_handler(constructor: Callable[..., Any]) -> CaseHandler:
    def run(ctx: CaseContext) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        arguments = _arguments(ctx.manifest, ctx.case_dir, ctx.transform)
        return _slot_prior_node(ctx.writer, constructor(**arguments)), []

    return run


def _output_only(fn: Callable[[CaseContext], dict[str, Any]]) -> CaseHandler:
    return lambda ctx: (fn(ctx), [])


_HANDLERS: dict[str, CaseHandler] = {
    **{name: _fit_handler(entry) for name, entry in _ENTRIES.items()},
    **dict.fromkeys(_PLAIN, _plain_handler),
    "kriging_conditional_dist": _seeded_plain_handler,
    **{name: _slot_prior_handler(fn) for name, fn in _SLOT_PRIORS.items()},
    **dict.fromkeys(
        GETTER_FUNCTIONS,
        _output_only(
            lambda ctx: getter_output_node(
                ctx.writer, ctx.function, ctx.manifest, ctx.case_dir, ctx.raw
            )
        ),
    ),
    **dict.fromkeys(
        _mrash_parity.FUNCTIONS,
        _output_only(
            lambda ctx: _mrash_parity.output_node(
                ctx.writer, ctx.function, ctx.manifest, ctx.case_dir
            )
        ),
    ),
    **dict.fromkeys(
        OUTCOME_FUNCTIONS,
        _output_only(
            lambda ctx: outcome_output_node(ctx.writer, ctx.function, ctx.manifest, ctx.case_dir)
        ),
    ),
    "susie_init_coef": _output_only(
        lambda ctx: _init_coef_node(ctx.writer, ctx.manifest, ctx.case_dir)
    ),
}


def _handled(function: str) -> bool:
    """Whether a parity handler compares the cases that call ``function``."""
    return function in _HANDLERS


def run_case(
    case_dir: Path,
    *,
    flip_bit: str | None = None,
    ignore_message_prefixes: Sequence[str] = (),
    transform: Transform | None = None,
) -> dict[str, Any]:
    """Run one golden case through the package and compare it with the oracle."""
    manifest = json.loads((case_dir / "manifest.json").read_text())
    function = manifest["call"].split("(")[0]
    if function in _NOT_EXPOSED:
        raise NotExposed(f"{function} {_NOT_EXPOSED[function]}")
    if function in _mrash_parity.FRESH_CALLS and not hasattr(_core, "_arma_reset"):
        raise NotExposed(f"{function} needs the fixture-only Armadillo stream controls")
    handler = _HANDLERS.get(function)
    if handler is None:
        return {
            "case_id": manifest["case_id"],
            "passed": False,
            "refused": f"missing Python parity handler for {function}",
        }
    with tempfile.TemporaryDirectory(prefix="susie-parity-") as scratch:
        actual_dir = Path(scratch)
        w = _Writer(actual_dir)
        trace: list[dict[str, Any]] = []
        with record() as messages, _raw() as raw, warnings.catch_warnings():
            warnings.simplefilter("ignore", SusieWarning)
            ctx = CaseContext(w, function, manifest, case_dir, raw, transform)
            try:
                output, trace = handler(ctx)
            except (NotImplementedError, TypeError) as error:
                return {"case_id": manifest["case_id"], "passed": False, "refused": str(error)}
            except FitLayoutError as error:
                return {"case_id": manifest["case_id"], "passed": False, "writer": str(error)}
            except ValueError as error:
                if not getattr(error, "r_stop", False):
                    return {"case_id": manifest["case_id"], "passed": False, "refused": str(error)}
                output = _error_node(w, str(error))
        if flip_bit is not None:
            _flip_bit(output, flip_bit, actual_dir)
        actual = {
            **manifest,
            "oracle": {"producer": "pysusie"},
            "output": output,
            "messages": [{"class": kind, "text": text} for kind, text in messages],
            "trace": trace,
        }
        (actual_dir / "manifest.json").write_text(json.dumps(actual))
        return _compare(
            case_dir, actual_dir, ignore_message_prefixes, kriging_loglr=flip_bit is None
        )


def _compare(
    golden_dir: Path,
    actual_dir: Path,
    ignore_message_prefixes: Sequence[str],
    *,
    kriging_loglr: bool,
) -> dict[str, Any]:
    if hasattr(_core, "parity_compare"):
        report = _core.parity_compare(
            str(golden_dir), str(actual_dir), list(ignore_message_prefixes), kriging_loglr
        )
    else:
        binary = os.environ.get("SUSIE_PARITY_BIN")
        if not binary:
            raise RuntimeError("Set SUSIE_PARITY_BIN to the parity executable for a release wheel")
        args = [binary, "check", str(golden_dir.absolute()), str(actual_dir), "--python-actual"]
        for prefix in ignore_message_prefixes:
            args.extend(("--ignore-message-prefix", prefix))
        if kriging_loglr:
            args.append("--kriging-loglr")
        completed = subprocess.run(args, capture_output=True, text=True, check=False)
        if completed.returncode not in (0, 1):
            raise ValueError(completed.stderr.strip())
        report = completed.stdout
    return json.loads(report)


def _describe(report: Mapping[str, Any]) -> str:
    if "refused" in report:
        return f"{report['case_id']}: refused: {report['refused']}"
    if "writer" in report:
        return f"{report['case_id']}: writer: {report['writer']}"
    divergence = report.get("divergence")
    if divergence is not None:
        first = divergence["first"]
        where = (
            f"trace record {divergence['record']} (iter {divergence['iter']}, l {divergence['l']})"
        )
        return f"{report['case_id']}: first diverging {where}: {first['path']} {first['detail']}"
    fields = ", ".join(f"{f['path']} ({f['mismatches']})" for f in report["fields"][:12])
    first = report["mismatches"][0] if report["mismatches"] else {}
    return f"{report['case_id']}: first {first.get('path')} {first.get('detail')}; fields: {fields}"


def run_slice(
    slice_dir: Path,
    *,
    flip_bit: str | None = None,
    ignore_message_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Run every case of one slice directory and summarize the results."""
    case_dirs = sorted(p.parent for p in slice_dir.glob("*/manifest.json"))
    if not case_dirs:
        raise FileNotFoundError(f"{slice_dir} holds no cases")
    summary: dict[str, Any] = {
        "slice": slice_dir.name,
        "cases": len(case_dirs),
        "matched": 0,
        "failed": [],
        "refused": [],
        "not_exposed": [],
        "trace_records_compared": 0,
        "tier_c": [],
    }
    for case_dir in case_dirs:
        try:
            report = run_case(
                case_dir, flip_bit=flip_bit, ignore_message_prefixes=ignore_message_prefixes
            )
        except NotExposed as reason:
            summary["not_exposed"].append(f"{case_dir.name}: {reason}")
            continue
        summary["trace_records_compared"] += report.get("trace_records", 0)
        if "loglr_max_abs_diff" in report:
            summary["tier_c"].append(
                {
                    "case": case_dir.name,
                    "field": "logLR",
                    "max_abs_diff": report["loglr_max_abs_diff"],
                    "bound": report["loglr_bound"],
                }
            )
        if report["passed"]:
            summary["matched"] += 1
        else:
            summary["refused" if "refused" in report else "failed"].append(_describe(report))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m susie_parity",
        description="Run golden corpus slices through the installed package at tier A.",
    )
    parser.add_argument(
        "--corpus", action="append", required=True, type=Path, help="a slice directory; repeatable"
    )
    parser.add_argument("--report", type=Path, help="write the summaries here as JSON")
    parser.add_argument(
        "--flip-bit",
        metavar="FIELD",
        help="negative control: flip one bit of this output field before comparing",
    )
    parser.add_argument(
        "--ignore-message-prefix",
        action="append",
        default=[],
        help="drop messages that start with this text from both sides; repeatable",
    )
    options = parser.parse_args(argv)
    summaries = []
    for slice_dir in options.corpus:
        summary = run_slice(
            slice_dir,
            flip_bit=options.flip_bit,
            ignore_message_prefixes=options.ignore_message_prefix,
        )
        summaries.append(summary)
        print(
            f"{summary['slice']}: {summary['matched']} of {summary['cases']} cases match, "
            f"{len(summary['failed'])} fail, {len(summary['refused'])} refused, "
            f"{len(summary['not_exposed'])} not exposed, "
            f"{summary['trace_records_compared']} trace records compared"
        )
        for line in (*summary["failed"], *summary["refused"]):
            print(f"  {line}")
    if options.report is not None:
        report = {
            "tier_a_platform": _core.TIER_A_PLATFORM,
            "flip_bit": options.flip_bit,
            "slices": summaries,
        }
        options.report.write_text(json.dumps(report, indent=2) + "\n")
    clean = all(not s["failed"] and not s["refused"] for s in summaries)
    return 0 if clean else 1
