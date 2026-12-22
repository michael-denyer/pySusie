"""Consolidated parity encoding for all 15 SuSiE getters and their fit-first oracle helpers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from pysusie._getters import (
    _posterior_samples,
    _susie_get_cs,
    coef,
    get_cs_correlation,
    predict,
    summary,
    susie_get_cs_attainable,
    susie_get_lfsr,
    susie_get_niter,
    susie_get_objective,
    susie_get_pip,
    susie_get_posterior_mean,
    susie_get_posterior_sd,
    susie_get_prior_variance,
    susie_get_residual_variance,
)
from pysusie._types import SusieFit

from .golden import (
    _NA_INTEGER,
    _RENAMED,
    _argument,
    _arguments,
    _fields,
    _sets_node,
    _Writer,
    fit_of,
    infer_fit_entry,
)

# Getters called directly on a serialized `susie` fit, mapped to the fit parameter name.
DIRECT_GETTERS = {
    "coef": "object",
    "predict": "object",
    "susie_get_pip": "res",
    "susie_get_posterior_mean": "res",
    "susie_get_posterior_sd": "res",
    "susie_get_cs": "res",
    "susie_get_lfsr": "res",
    "susie_get_objective": "res",
    "susie_get_niter": "res",
    "susie_get_prior_variance": "res",
    "susie_get_residual_variance": "res",
    "summary": "object",
}

# Fit-first getter helpers, mapped to the arguments each keeps for itself.
FIT_FIRST_HELPERS = {
    "get_cs_case": ("cs_extension_corr", "Xcorr", "coverage", "min_abs_corr"),
    "coef_case": (),
    "predict_case": ("newx", "type"),
    "posterior_mean_case": ("getter_prior_tol",),
    "posterior_sd_case": ("getter_prior_tol",),
    "pip_case": ("prune_by_cs", "getter_prior_tol"),
    "posterior_samples_case": ("num_samples",),
    "cs_attainable_case": ("coverage", "ethres", "dedup"),
    "cs_correlation_case": ("max", "Xcorr", "neither"),
}

GETTER_FUNCTIONS = set(DIRECT_GETTERS) | set(FIT_FIRST_HELPERS)


def _susie_summary_node(w: _Writer, s: Any) -> dict:
    """``summary.susie``'s value: two data frames, numbered as R numbers them."""
    v = s.vars
    vars_node = w.data_frame(
        {
            "variable": w.f64(v["variable"] + 1.0),
            "variable_prob": w.f64(v["variable_prob"]),
            "cs": w.f64(np.where(v["cs"] < 0, -1.0, v["cs"] + 1.0)),
        },
        w.i32(v["variable"] + 1),
    )
    if s.cs is None:
        cs_node = w.null()
    else:
        c = s.cs
        cs_node = w.data_frame(
            {
                "cs": w.i32(c["cs"] + 1),
                "cs_log10bf": w.f64(c["cs_log10bf"]),
                "cs_avg_r2": w.f64(c["cs_avg_r2"]),
                "cs_min_r2": w.f64(c["cs_min_r2"]),
                "variable": w.strs([",".join(str(j + 1) for j in vs) for vs in c["variable"]]),
            },
            w.i32(np.arange(1, len(c["cs"]) + 1)),
        )
    return w.list({"vars": vars_node, "cs": cs_node}, {"class": w.strs(["summary.susie", "list"])})


def _getter_value(
    w: _Writer,
    function: str,
    fit: SusieFit,
    own: Mapping[str, Any],
    fit_args: Mapping[str, Any],
    seed: int,
    state: Any,
) -> dict:
    if function in ("coef", "coef_case"):
        return w.f64(coef(fit))
    if function in ("predict", "predict_case"):
        value = predict(fit, own.get("newx"), own.get("type", "response"))
        return w.null() if value is None else w.f64(value)
    tol = own.get("prior_tol", own.get("getter_prior_tol", 1e-9))
    if function in ("susie_get_posterior_mean", "posterior_mean_case"):
        return w.f64(susie_get_posterior_mean(fit, tol))
    if function in ("susie_get_posterior_sd", "posterior_sd_case"):
        return w.f64(susie_get_posterior_sd(fit, tol))
    if function in ("susie_get_pip", "pip_case"):
        return w.f64(susie_get_pip(fit, own.get("prune_by_cs", False), tol))
    if function == "susie_get_lfsr":
        return w.f64(susie_get_lfsr(fit))
    if function == "susie_get_objective":
        return w.f64(
            susie_get_objective(fit, own.get("last_only", True), own.get("warning_tol", 1e-6))
        )
    if function == "susie_get_niter":
        niter = susie_get_niter(fit)
        return w.i32(_NA_INTEGER if niter is None else niter)
    if function == "susie_get_prior_variance":
        return w.f64(susie_get_prior_variance(fit))
    if function == "susie_get_residual_variance":
        return w.f64(susie_get_residual_variance(fit))
    if function == "summary":
        return _susie_summary_node(w, summary(fit))
    if function == "posterior_samples_case":
        samples, seed_after = _posterior_samples(fit, own["num_samples"], seed, state, stacklevel=3)
        value = w.list({"b": w.f64(samples.b), "gamma": w.f64(samples.gamma)})
        return w.list({"value": value, "seed_after": w.i32(seed_after)})
    if function == "cs_attainable_case":
        return _sets_node(w, SimpleNamespace(sets=susie_get_cs_attainable(fit, **own)))
    if function == "cs_correlation_case":
        max_ = own.get("max", False)
        if own.get("neither"):
            corr = get_cs_correlation(fit, max=max_)
        elif own.get("Xcorr") is not None:
            corr = get_cs_correlation(fit, Xcorr=own["Xcorr"], max=max_)
        else:
            corr = get_cs_correlation(fit, X=fit_args["X"], max=max_)
        if corr is None:
            return w.lgl(_NA_INTEGER)
        if isinstance(corr, float):
            return w.f64(corr)
        names = w.strs(fit.sets.names)
        return w.f64(corr, {"dimnames": w.unnamed([names, names])})
    cs_args = {k: v for k, v in own.items() if k != "res"}
    sets = _susie_get_cs(fit, seed=seed, state=state, **cs_args)
    return _sets_node(w, SimpleNamespace(sets=sets))


def getter_output_node(
    w: _Writer, function: str, manifest: Mapping[str, Any], case_dir: Path, raw: Mapping[str, Any]
) -> dict:
    """Runs a direct getter or fit-first getter helper and encodes its output."""
    if function in DIRECT_GETTERS:
        inputs = _fields(manifest["inputs"])
        fit = fit_of(inputs[DIRECT_GETTERS[function]], case_dir)
        own = {
            _RENAMED.get(name, name): _argument(name, node, case_dir)
            for name, node in inputs.items()
            if name != DIRECT_GETTERS[function]
        }
        return _getter_value(w, function, fit, own, {}, manifest["seed"], None)
    arguments = _arguments(manifest, case_dir)
    own = {name: arguments.pop(name) for name in FIT_FIRST_HELPERS[function] if name in arguments}
    if function == "get_cs_case" and "Xcorr" not in own and "X" in arguments:
        own["X"] = arguments["X"]
    entry = infer_fit_entry(arguments)
    fit = entry(**arguments, seed=manifest["seed"])
    return _getter_value(w, function, fit, own, arguments, manifest["seed"], raw.get("seed_after"))
