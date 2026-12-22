"""Encoding of ``SusieFit``, traces, diagnostics, ``susie_init_coef``, and plain helpers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from pysusie import _codec
from pysusie._fit import susie_init_coef
from pysusie._ld import LD, estimate_s_rss, kriging_rss
from pysusie._stats import (
    calc_z,
    compute_marginal_bhat_shat,
    compute_suff_stat,
    is_symmetric_matrix,
    univariate_regression,
)
from pysusie._types import Named, SusieFit

from .golden import _NA_INTEGER, NotExposed, _leaf, _sets_node, _Writer
from .sparse import sparse_x

# The columns of each table of `fit$trace`, in R's order, with their R type.
_TRACE_TABLES = {
    "alpha": {
        "iteration": "i32",
        "effect": "index",
        "variable": "index",
        "variable_name": "str",
        "alpha": "f64",
    },
    "effect": {
        "iteration": "i32",
        "effect": "index",
        "V": "f64",
        "sigma2": "f64",
        "lambda_bias": "f64",
        "effect_lbf": "f64",
        "top_variable": "index",
        "top_variable_name": "str",
        "top_alpha": "f64",
        "top_lbf": "f64",
        "max_lbf_variable": "f64",
        "kept_effect": "lgl",
        "n_alpha_above_background": "f64",
        "alpha_mass_above_background": "f64",
    },
    "iteration": {
        "iteration": "i32",
        "sigma2": "f64",
        "lambda_bias": "f64",
        "max_alpha": "f64",
        "n_effects_kept": "i32",
        "n_effects_alpha_gt_half": "i32",
        "max_pip": "f64",
        "n_pip_gt_0.1": "i32",
        "n_alpha_entries": "i32",
    },
}

_DIAGNOSIS_ITERATION = {
    "iteration": "i32",
    "lambda_bias": "f64",
    "B_effective": "f64",
    "B": "f64",
    "sigma2": "f64",
    "mean_r2": "f64",
    "median_r2": "f64",
    "max_r2": "f64",
    "mean_s": "f64",
    "median_s": "f64",
    "max_s": "f64",
    "cor_r2_s": "f64",
    "Q_art": "f64",
    "artifact_flag": "lgl",
    "low_eigen_count": "f64",
}
_DIAGNOSIS_FINAL = {
    "lambda_bias": "f64",
    "B_effective": "f64",
    "B": "f64",
    "Q_art": "f64",
    "artifact_flag": "lgl",
    "R_sensitivity_flag": "lgl",
    "R_reliability_flag": "lgl",
    "low_eigen_count": "f64",
}
_CS_SENSITIVITY = {
    "cs": "str",
    "effect": "index",
    "cs_size": "i32",
    "cs_max_bf_attenuation": "f64",
    "cs_weighted_bf_attenuation": "f64",
    "cs_sensitivity_label": "str",
    "is_sensitive": "lgl",
    "threshold": "f64",
    "top_sensitive_variable": "index",
    "top_sensitive_variable_name": "str",
    "top_sensitive_variable_attenuation": "f64",
}


def _trace_column(w: _Writer, kind: str, values: Sequence[Any] | None) -> dict:
    if kind == "str":
        return w.strs(values)
    if kind == "index":
        return w.i32([_NA_INTEGER if value is None else value + 1 for value in values])
    if kind == "lgl":
        return w.lgl([_NA_INTEGER if value is None else int(value) for value in values])
    if kind == "i32":
        values = [_NA_INTEGER if value is None else value for value in values]
    return {"f64": w.f64, "i32": w.i32}[kind](values)


def _trace_table(w: _Writer, values: Mapping[str, Any], columns: Mapping[str, str]) -> dict:
    rows = len(next(iter(values.values())))
    nodes = {column: _trace_column(w, kind, values[column]) for column, kind in columns.items()}
    return w.data_frame(nodes, w.i32(np.arange(1, rows + 1)))


def _diagnosis_node(w: _Writer, diagnosis: Mapping[str, Any]) -> dict:
    iteration = diagnosis["iteration"]
    last = {name: [value] for name, value in diagnosis["final"].items()}
    return w.list(
        {
            "iteration": w.null()
            if iteration is None
            else _trace_table(w, iteration, _DIAGNOSIS_ITERATION),
            "final": _trace_table(w, last, _DIAGNOSIS_FINAL),
        }
    )


def _trace_node(w: _Writer, trace: Mapping[str, Any]) -> dict:
    tables = {}
    for table, columns in _TRACE_TABLES.items():
        rows = len(trace[table]["iteration"])
        nodes = {
            column: _trace_column(w, kind, trace[table].get(column))
            for column, kind in columns.items()
        }
        if table == "effect" and "slot_weight" in trace[table]:
            nodes["slot_weight"] = w.f64(trace[table]["slot_weight"])
        if table == "effect" and "tau2" in trace[table]:
            nodes["tau2"] = w.f64(trace[table]["tau2"])
        tables[table] = w.data_frame(nodes, w.i32(np.arange(1, rows + 1)))
    meta = trace["meta"]
    names = meta["variable_names"]
    diagnosis, sensitivity = trace["diagnosis"], trace["cs_sensitivity"]
    tables["diagnosis"] = w.null() if diagnosis is None else _diagnosis_node(w, diagnosis)
    tables["cs_sensitivity"] = (
        w.null() if sensitivity is None else _trace_table(w, sensitivity, _CS_SENSITIVITY)
    )
    tables["meta"] = w.list(
        {
            "p": w.i32(meta["p"]),
            "L": w.i32(meta["L"]),
            "niter": w.i32(_NA_INTEGER if meta["niter"] is None else meta["niter"]),
            "min_max_alpha": w.f64(meta["min_max_alpha"]),
            "min_alpha": w.f64(meta["min_alpha"]),
            "variable_names": w.null() if names is None else w.strs(names),
            "alpha_is_thresholded": w.lgl(1),
        }
    )
    return w.list(tables, {"class": w.strs(["susie_track", "list"])})


class FitLayoutError(Exception):
    """The decoded fit cannot be laid out as the core's ``r_fields``."""


_FIT_ATTRIBUTES = frozenset(f.name for f in dataclasses.fields(SusieFit))


def _r_value(fit: SusieFit, name: str) -> Any:
    if name == "null_index":
        return _codec.to_r(fit.null_index)
    if name == "niter" and fit.niter is None:
        return _NA_INTEGER
    if name in _FIT_ATTRIBUTES:
        return getattr(fit, name)
    return None if fit.mismatch is None else fit.mismatch.get(name)


def _of_value(encode: Callable[[_Writer, Any], dict]) -> Callable[..., dict]:
    return lambda w, fit, raw, name, value: encode(w, value)


def _variable_matrix(w: _Writer, fit: SusieFit, raw: Any, name: str, value: Any) -> dict:
    if fit.variable_names is None:
        return w.f64(value)
    return w.f64(value, {"dimnames": w.unnamed([w.null(), w.strs(fit.variable_names)])})


def _single_panel_fits(
    w: _Writer, fit: SusieFit, raw: Mapping[str, Any], name: str, value: Any
) -> dict:
    layouts = raw.get("single_panel_fits")
    if layouts is None or len(layouts) != len(value):
        raise FitLayoutError(
            f"the fit holds {len(value)} single-panel fits, and the core lays out "
            f"{0 if layouts is None else len(layouts)}"
        )
    nodes = []
    for at, (sub, layout) in enumerate(zip(value, layouts), start=1):
        if sub is None:
            nodes.append(w.null())
            continue
        try:
            nodes.append(_fit_node(w, sub, layout))
        except FitLayoutError as error:
            raise FitLayoutError(f"{name}[[{at}]]: {error}") from error
    return w.unnamed(nodes)


def _flag(w: _Writer, value: bool | None) -> dict:
    return w.lgl(_NA_INTEGER if value is None else int(value))


def _number(w: _Writer, value: Any) -> dict:
    return w.i32(value) if isinstance(value, int) and not isinstance(value, bool) else w.f64(value)


_REGION_KINDS = {
    "R_mismatch_method": "str",
    "Q_art": "f64",
    "artifact_evaluable": "lgl",
    "artifact_flag": "lgl",
    "low_eigen_count": "i32",
    "low_eigen_fraction": "f64",
    "eig_delta": "f64",
    "mode_label": "str",
}


def _region_field(w: _Writer, name: str, value: Any) -> dict:
    kind = _REGION_KINDS[name]
    if kind == "str":
        return w.strs([value])
    if kind == "lgl":
        return w.lgl(int(value))
    return w.i32(value) if kind == "i32" else w.f64(value)


def _init_node(w: _Writer, init: Mapping[str, Any]) -> dict:
    return w.list(
        {
            "method": w.strs([init["method"]]),
            "ld_coherence": w.f64(init["ld_coherence"]),
            "lambda_bias": w.f64(init["lambda_bias"]),
            "Q_art": w.f64(init["Q_art"]),
            "artifact_flag": _flag(w, init["artifact_flag"]),
        }
    )


_TRACE_ROW_KINDS = {
    "sweep": "i32",
    "phase": "str",
    "R_mismatch": "str",
    "R_mismatch_method": "str",
    "n_effects": "i32",
    "n_nonzero_lbf": "i32",
    "artifact_flag": "lgl",
    "low_eigen_count": "i32",
}


def _mismatch_trace_node(w: _Writer, rows: Sequence[Mapping[str, Any]]) -> dict:
    def field(name: str, value: Any) -> dict:
        kind = _TRACE_ROW_KINDS.get(name, "f64")
        if name == "B":
            return _number(w, value)
        if kind == "str":
            return w.strs([value])
        if kind == "lgl":
            return w.lgl(int(value))
        return w.i32(value) if kind == "i32" else w.f64(value)

    return w.unnamed([w.list({name: field(name, v) for name, v in row.items()}) for row in rows])


def _ser_model_node(w: _Writer, ser: Mapping[str, Any]) -> dict:
    dimnames = None
    names = ser["variable_names"]
    if names is not None:
        dimnames = {"dimnames": w.unnamed([w.null(), w.strs(names)])}
    null_index = ser["null_index"]
    r_null = _codec.to_r(null_index)
    integer = null_index is not None and ser["null_index_is_integer"]
    null_node = w.i32(r_null) if integer else w.f64(float(r_null))
    sets = SimpleNamespace(sets=ser["sets"])
    return w.list(
        {
            "alpha": w.f64(ser["alpha"], dimnames),
            "mu": w.f64(ser["mu"], dimnames),
            "mu2": w.f64(ser["mu2"], dimnames),
            "lbf": w.f64(ser["lbf"]),
            "lbf_variable": w.f64(ser["lbf_variable"], dimnames),
            "V": w.f64(ser["V"]),
            "KL": w.f64(ser["KL"]),
            "sigma2": w.f64(ser["sigma2"]),
            "pi": w.named_vector(ser["pi"], ser["names"].get("pi")),
            "null_index": null_node,
            "niter": w.i32(1),
            "converged": _flag(w, None),
            "pip": w.named_vector(ser["pip"], names),
            "z": w.named_vector(ser["z"], ser["names"].get("z")),
            **({"sets": _sets_node(w, sets)} if ser["sets"] is not None else {}),
        },
        {"class": w.strs(["susie", "list"])},
    )


def _attenuation_node(w: _Writer, bf: Mapping[str, Any]) -> dict:
    set_names = list(bf["set_names"])
    by_set = {"names": w.strs(set_names)} if set_names else None

    def numbers(values: Sequence[int | None]) -> dict:
        return w.i32([_NA_INTEGER if v is None else v + 1 for v in values])

    def with_names(node: dict) -> dict:
        return w.with_attrs(node, by_set)

    return w.list(
        {
            "variant_max": w.f64(bf["variant_max"]),
            "variant_component": numbers(bf["variant_component"]),
            "variant_label": w.strs(bf["variant_label"]),
            "cs_max": w.f64(bf["cs_max"], by_set),
            "cs_weighted": w.f64(bf["cs_weighted"], by_set),
            "cs_label": with_names(w.strs(bf["cs_label"])),
            "cs_top_variable": with_names(numbers(bf["cs_top_variable"])),
            "cs_top_attenuation": w.f64(bf["cs_top_attenuation"], by_set),
            "threshold": w.f64(bf["threshold"]),
        }
    )


def _diagnostics_node(w: _Writer, d: Mapping[str, Any]) -> dict:
    out = {}
    for name, value in d.items():
        if name == "names":
            continue
        if name == "B":
            out[name] = _number(w, value)
        elif name == "p":
            out[name] = w.i32(value)
        elif name == "Rhat_diag_deviation":
            out[name] = w.named_vector(value, d["names"].get(name))
        elif name == "R_mismatch":
            out[name] = w.strs([value])
        elif name in _REGION_KINDS:
            out[name] = _region_field(w, name, value)
        elif name == "R_mismatch_trace":
            out[name] = _mismatch_trace_node(w, value)
        elif name == "R_mismatch_init":
            out[name] = _init_node(w, value)
        elif name == "ser_model":
            out[name] = _ser_model_node(w, value)
        elif name == "bf_attenuation":
            out[name] = _attenuation_node(w, value)
        elif name in ("R_sensitivity_flag", "R_reliability_flag", "SER_fallback"):
            out[name] = w.lgl(int(value))
        else:
            out[name] = w.f64(value)
    return w.list(out)


# How the parity writer encodes each kind of field the core's r_fields name.
_KIND_NODES: dict[str, Callable[..., dict]] = {
    "double": _of_value(lambda w, v: w.f64(v)),
    "matrix": _of_value(lambda w, v: w.f64(v)),
    "variable_matrix": _variable_matrix,
    "column": _of_value(lambda w, v: w.f64(np.asarray(v).reshape(-1, 1))),
    "named": lambda w, fit, raw, name, value: w.named_vector(value, fit.names.get(name)),
    "integer": _of_value(lambda w, v: w.i32(v)),
    "logical": _of_value(lambda w, v: w.lgl(int(v))),
    "string": _of_value(lambda w, v: w.strs([v])),
    "null": _of_value(lambda w, v: w.null()),
    "lbf_grid": _of_value(lambda w, v: w.unnamed([w.f64(g) for g in v])),
    "sets": lambda w, fit, raw, name, value: _sets_node(w, fit),
    "trace": _of_value(lambda w, v: _trace_node(w, v)),
    "R_finite_diagnostics": _of_value(lambda w, v: _diagnostics_node(w, v)),
    "R_mismatch_init": _of_value(lambda w, v: _init_node(w, v)),
    "R_mismatch_trace": _of_value(lambda w, v: _mismatch_trace_node(w, v)),
    "ser_model": _of_value(lambda w, v: _ser_model_node(w, v)),
    "bf_attenuation": _of_value(lambda w, v: _attenuation_node(w, v)),
    "single_panel_fits": _single_panel_fits,
}


def _fit_node(w: _Writer, fit: SusieFit, raw: Mapping[str, Any]) -> dict:
    """The fit as the oracle encodes R's `susie` object, in the core's layout of it."""
    fields = {}
    for name, kind in raw["r_fields"]:
        if name in fields:
            raise FitLayoutError(f"the core lays out {name} twice")
        value = _r_value(fit, name)
        if value is None and kind != "null":
            raise FitLayoutError(
                f"R's object holds {name}: the core lays out a field the decoded fit does not hold"
            )
        if value is not None and kind == "null":
            raise FitLayoutError(
                f"R's object holds NULL for {name}, but the decoded fit holds a value"
            )
        encode = _KIND_NODES.get(kind)
        if encode is None:
            raise FitLayoutError(f"the core lays out {name} as {kind}, which has no encoder")
        fields[name] = encode(w, fit, raw, name, value)
    return w.list(fields, {"class": w.strs(["susie"])})


def _ser_trace(w: _Writer, records: Sequence[tuple]) -> list[dict]:
    """The state after each single-effect update, as the oracle's tracer records it."""
    out = []
    iteration = 0
    for _, effect, alpha, mu, mu2, v, lbf, kl, sigma2 in records:
        iteration += effect == 1
        fields = {
            "alpha": w.f64(alpha),
            "mu": w.f64(mu),
            "mu2": w.f64(mu2),
            "V": w.f64(v),
            "lbf": w.f64(lbf),
            "KL": w.f64(kl),
            "sigma2": w.f64(sigma2),
        }
        out.append({"iter": iteration, "l": effect, "fields": w.list(fields)})
    return out


def _init_coef_node(w: _Writer, manifest: Mapping[str, Any], case_dir: Path) -> dict:
    """Runs a `susie_init_coef()` case, which returns a starting point, and encodes it."""
    inputs = dict(zip(manifest["inputs"]["names"], manifest["inputs"]["items"], strict=True))
    index = _leaf(inputs["coef_index"], case_dir).astype(np.int64) - 1
    value = _leaf(inputs["coef_value"], case_dir)
    (p,) = _leaf(inputs["p"], case_dir).tolist()
    init = susie_init_coef(index, value, p)
    fields = {"alpha": w.f64(init.alpha), "mu": w.f64(init.mu), "mu2": w.f64(init.mu2)}
    return w.list(fields, {"class": w.strs(["susie", "list"])})


def _reject_named(function: str, arguments: Mapping[str, Any], *names: str) -> None:
    for name in names:
        if isinstance(arguments.get(name), Named):
            raise NotExposed(f"{function}() output names/dimnames are not exposed")


def _plain_node(w: _Writer, function: str, arguments: dict[str, Any]) -> dict:
    """Runs a call that returns no fit and encodes its value as the oracle does."""
    if function == "eigen":
        if arguments.pop("symmetric") is not True:
            raise NotExposed("eigen() of a matrix that is not declared symmetric")
        eigen = LD(arguments.pop("x")).eigen
        fields = {"values": w.f64(eigen.values), "vectors": w.f64(eigen.vectors)}
        return w.list(fields, {"class": w.strs(["eigen"])})
    if function == "estimate_s_rss":
        return w.f64(estimate_s_rss(**arguments))
    if function == "susieR:::is_symmetric_matrix":
        return w.lgl(is_symmetric_matrix(**arguments))
    if function == "univariate_regression":
        _reject_named(function, arguments, "X", "y", "Z")
        out = univariate_regression(**arguments)
        fields = {"betahat": w.f64(out.betahat), "sebetahat": w.f64(out.sebetahat)}
        if out.residuals is not None:
            fields["residuals"] = w.f64(out.residuals)
        return w.list(fields)
    if function == "calc_z":
        return w.f64(calc_z(**arguments))
    if function == "compute_marginal_bhat_shat":
        _reject_named(function, arguments, "X", "Y")
        out = compute_marginal_bhat_shat(**arguments)
        return w.list({"Bhat": w.f64(out.Bhat), "Shat": w.f64(out.Shat)})
    if function == "sparse_suff_stat_case":
        arguments["X"] = sparse_x(arguments)
    if function in ("compute_suff_stat", "sparse_suff_stat_case"):
        _reject_named(function, arguments, "X", "y")
        out = compute_suff_stat(**arguments)
        return w.list(
            {
                "XtX": w.f64(out.XtX),
                "Xty": w.f64(out.Xty),
                "yty": w.f64(out.yty),
                "n": w.i32(out.n),
                "y_mean": w.f64(out.y_mean),
                "X_colmeans": w.f64(out.X_colmeans),
            }
        )
    table = kriging_rss(**arguments)
    columns = {
        "z": w.f64(table.z),
        "condmean": w.f64(table.condmean),
        "condvar": w.f64(table.condvar),
        "z_std_diff": w.f64(table.z_std_diff),
        "logLR": w.f64(table.logLR),
    }
    rows = w.i32(np.arange(1, table.z.size + 1)) if table.names is None else w.strs(table.names)
    return w.list(columns, {"class": w.strs(["data.frame"]), "row.names": rows})
