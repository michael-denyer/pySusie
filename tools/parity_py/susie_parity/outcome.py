"""Parity encoding for ``susie_post_outcome_configuration``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from susie_rs._outcome import OutcomeConfiguration, OutcomeSummary
from susie_rs._outcome import susie_post_outcome_configuration as _outcome

from .golden import _NA_INTEGER, _class, _fields, _leaf, _Writer, fit_arguments_from_node, fit_of

OUTCOME_FUNCTIONS = {"susie_post_outcome_configuration", "outcome_case", "outcome_summary_case"}

_OUTCOME_ARGS = (
    "by",
    "outcome_names",
    "method",
    "prob_thresh",
    "single_effect_lfsr_cutoff",
    "cs_only",
    "p1",
    "p2",
    "p12",
)


def _plain(node: Mapping[str, Any], case_dir: Path) -> Any:
    """An argument of the analysis as a Python caller would pass it."""
    kind = node["kind"]
    if kind == "null":
        return None
    if kind == "str":
        values = node["values"]
        return values[0] if len(values) == 1 else list(values)
    if kind == "list":
        raise ValueError("a list argument of the analysis")
    data = _leaf(node, case_dir).ravel(order="F")
    if kind == "lgl":
        values = [None if v == _NA_INTEGER else bool(v) for v in data.tolist()]
    elif kind == "i32":
        values = [None if v == _NA_INTEGER else v for v in data.tolist()]
    else:
        values = data.tolist()
    return values[0] if len(values) == 1 else values


def _input(node: Mapping[str, Any], case_dir: Path) -> Any:
    if "susie" in _class(node):
        return fit_of(node, case_dir)
    items = [fit_of(item, case_dir) for item in node["items"]]
    names = node.get("names")
    if names is None:
        return items
    if len(set(names)) != len(names):
        raise ValueError("a named input whose names repeat")
    return dict(zip(names, items, strict=True))


def _data_frame(w: _Writer, columns: Mapping[str, dict], rows: int) -> dict:
    return w.data_frame(columns, w.i32(np.arange(1, rows + 1)))


def _named(w: _Writer, node: dict, names: list[str]) -> dict:
    return w.with_attrs(node, {"names": w.strs(names)})


def _tuple_node(w: _Writer, t: Any, traits: list[str]) -> dict:
    n_configs, n = t.configs.shape
    columns = {name: w.i32(t.configs[:, k]) for k, name in enumerate(traits)}
    columns["config_prob"] = w.f64(t.config_prob)
    summary = w.list(
        {
            "cs_indices": w.strs(list(t.cs_labels)),
            "logBF_outcome": w.f64(t.logBF_trait),
            "posthoc_prob": w.f64(t.marginal_prob),
            "active": w.lgl(t.active.astype(np.int32)),
        },
        {"class": w.strs(["data.frame"]), "row.names": w.strs(traits)},
    )
    configs = w.with_attrs(
        w.i32(t.configs),
        {"dimnames": w.unnamed([w.null(), w.strs([f"trait_{k}" for k in range(1, n + 1)])])},
    )
    raw = w.list(
        {
            "cs_indices": _named(w, w.i32(np.asarray(t.cs_indices) + 1), traits),
            "cs_labels": _named(w, w.strs(list(t.cs_labels)), traits),
            "logBF_trait": _named(w, w.f64(t.logBF_trait), traits),
            "configs": configs,
            "config_prob": w.f64(t.config_prob),
            "marginal_prob": _named(w, w.f64(t.marginal_prob), traits),
            "active": _named(w, w.lgl(t.active.astype(np.int32)), traits),
        }
    )
    return w.list(
        {
            "config_probability": _data_frame(w, columns, n_configs),
            "config_summary": summary,
        },
        {"raw": raw},
    )


def _coloc_node(w: _Writer, table: Any, verdict: Any = None, top_pp: Any = None) -> dict:
    columns = {
        "trait1": w.strs(list(table.trait1)),
        "trait2": w.strs(list(table.trait2)),
        "l1": w.i32([_NA_INTEGER if v is None else v + 1 for v in table.l1]),
        "l2": w.i32([_NA_INTEGER if v is None else v + 1 for v in table.l2]),
        "hit1": w.strs(list(table.hit1)),
        "hit2": w.strs(list(table.hit2)),
    }
    pp = table.pp.reshape(len(table), 5)
    for h in range(5):
        columns[f"PP.H{h}"] = w.f64(pp[:, h])
    if verdict is not None:
        columns["verdict"] = w.strs(list(verdict))
        columns["top_pp"] = w.f64(top_pp)
    if len(table) == 0:
        return w.list(columns, {"class": w.strs(["data.frame"]), "row.names": w.i32([])})
    return _data_frame(w, columns, len(table))


def _configuration_node(w: _Writer, x: OutcomeConfiguration) -> dict:
    traits = list(x.trait_names)
    if x.susiex is not None:
        items = [_tuple_node(w, t, traits) for t in x.susiex.values()]
        body = {"susiex": w.list(dict(zip(x.susiex, items, strict=True)))}
        if not items:
            body = {"susiex": w.unnamed([])}
    else:
        body = {"coloc_pairwise": _coloc_node(w, x.coloc_pairwise)}
    return w.list(
        body,
        {
            "prob_thresh": w.f64(x.prob_thresh),
            "single_effect_lfsr_cutoff": w.f64(x.single_effect_lfsr_cutoff),
            "method": w.strs([x.method]),
            "class": w.strs(["susie_post_outcome_configuration", "list"]),
        },
    )


def _summary_node(w: _Writer, s: OutcomeSummary) -> dict:
    susiex = w.null()
    if s.susiex is not None:
        t = s.susiex
        columns = {"tuple": w.strs(list(t.tuple))}
        columns.update({name: w.f64(p) for name, p in t.probs.items()})
        columns["top_pattern"] = w.strs(list(t.top_pattern))
        columns["top_prob"] = w.f64(t.top_prob)
        susiex = _data_frame(w, columns, len(t.tuple))
    coloc = w.null()
    if s.coloc_pairwise is not None:
        c = s.coloc_pairwise
        coloc = _coloc_node(w, c.table, c.verdict, c.top_pp)
    color = w.strs(["auto"]) if s.color == "auto" else w.lgl(int(bool(s.color)))
    node = w.list(
        {
            "susiex": susiex,
            "susiex_n_total": w.i32(s.susiex_n_total),
            "susiex_n_kept": w.i32(s.susiex_n_kept),
            "coloc_pairwise": coloc,
            "coloc_n_total": w.i32(s.coloc_n_total),
            "coloc_n_kept": w.i32(s.coloc_n_kept),
            "prob_thresh": w.f64(s.prob_thresh),
            "ambiguous_lower": w.f64(s.ambiguous_lower),
            "signal_only": w.lgl(int(s.signal_only)),
            "color": color,
        },
        {"class": w.strs(["summary.susie_post_outcome_configuration", "list"])},
    )
    text = s.format(color=s.color is True)
    lines = text[:-1].split("\n") if text.endswith("\n") else text.split("\n")
    return w.list({"summary": node, "print": w.strs(lines)})


def outcome_output_node(
    w: _Writer, function: str, manifest: Mapping[str, Any], case_dir: Path
) -> dict:
    """Runs an outcome configuration / summary case and encodes its value."""
    inputs = _fields(manifest["inputs"])
    args = {name: _plain(inputs[name], case_dir) for name in _OUTCOME_ARGS if name in inputs}
    if function == "outcome_case":
        traits = inputs["traits"]
        fits = []
        for item in traits["items"]:
            entry, arguments = fit_arguments_from_node(item, case_dir)
            fits.append(entry(**arguments, seed=manifest["seed"]))
        names = traits.get("names")
        value: Any = fits if names is None else dict(zip(names, fits, strict=True))
    else:
        value = _input(inputs["input"], case_dir)
    result = _outcome(value, **args)
    if function != "outcome_summary_case":
        return w.null() if result is None else _configuration_node(w, result)
    summary_args = {}
    if "summary_args" in inputs:
        given = inputs["summary_args"]
        summary_args = {
            name: _plain(item, case_dir)
            for name, item in zip(given["names"], given["items"], strict=True)
        }
    return _summary_node(w, result.summary(**summary_args))
