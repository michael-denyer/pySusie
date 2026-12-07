"""The mr.ash cases of the golden corpus for :mod:`susie_parity`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from susie_rs import _core
from susie_rs._mrash import (
    MrAshFit,
    _refuse_unstable_armadillo,
    absolute_order,
    get_full_posterior,
    mr_ash,
    mr_ash_rss,
    path_order,
    univar_order,
)

from .golden import _leaf, _Writer

FUNCTIONS = {
    "mr.ash",
    "mr_ash_fresh",
    "mr_ash_coef_case",
    "mr_ash_predict_case",
    "mr_ash_full_posterior_case",
    "univar.order",
    "absolute.order",
    "path.order",
    "mr.ash.rss",
    "random_order_fresh",
}
KERNELS = {"susieR:::caisa_cpp", "susieR:::mr_ash_rss_cpp"}
FRESH_CALLS = {"mr_ash_fresh", "random_order_fresh"}

_DOTTED = {
    "max.iter": "max_iter",
    "min.iter": "min_iter",
    "beta.init": "beta_init",
    "update.pi": "update_pi",
    "update.sigma2": "update_sigma2",
    "update.order": "update_order",
}


def _value(node: Mapping[str, Any], case_dir: Path) -> Any:
    kind = node["kind"]
    if node.get("attrs"):
        raise ValueError(f"an argument carries attributes: {node['attrs']['names']}")
    if kind == "null":
        return None
    if kind == "str":
        (value,) = node["values"]
        return value
    if kind == "list":
        items = [_value(item, case_dir) for item in node["items"]]
        names = node.get("names")
        return items if names is None else dict(zip(names, items, strict=True))
    data = _leaf(node, case_dir)
    return data.astype(bool) if kind == "lgl" else data


def _scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        (item,) = value.tolist()
        return item
    return value


def _arguments(manifest: Mapping[str, Any], case_dir: Path) -> dict[str, Any]:
    inputs = manifest["inputs"]
    return {
        name: _value(node, case_dir)
        for name, node in zip(inputs["names"], inputs["items"], strict=True)
    }


def _fit_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in arguments.items():
        key = _DOTTED.get(name, name)
        if key in ("X", "y", "sa2", "pi", "beta_init", "Z"):
            out[key] = value
        elif key == "update_order":
            out[key] = value if isinstance(value, str) else np.trunc(value - 1).astype(np.int64)
        elif key == "tol":
            out[key] = {k: _scalar(v) for k, v in value.items()}
        elif key == "verbose":
            continue
        else:
            out[key] = _scalar(value)
    out["verbose"] = False
    return out


def _fresh_stream(burn: Any) -> None:
    _core._arma_reset()
    for call in burn or []:
        p, numiter = (int(v) for v in call)
        _core._arma_random_order(p, numiter)


def _fit_node(w: _Writer, fit: MrAshFit) -> dict:
    d = fit.data
    attrs = {}
    if d.scaled_center is not None:
        attrs["scaled:center"] = w.f64(d.scaled_center)
    if d.scaled_scale is not None:
        attrs["scaled:scale"] = w.f64(d.scaled_scale)
    data = {
        "X": w.f64(d.X, attrs or None),
        "y": w.f64(d.y),
        "Z": w.null() if d.Z is None else w.f64(d.Z),
        "ZtZiZX": w.f64(d.ZtZiZX),
        "ZtZiZy": w.f64(d.ZtZiZy),
        "w": w.f64(d.w),
        "sa2": w.f64(d.sa2),
    }
    fields = {
        "beta": w.f64(fit.beta),
        "sigma2": w.f64(fit.sigma2),
        "pi": w.f64(fit.pi),
        "iter": w.i32(fit.iter),
        "varobj": w.f64(fit.varobj),
        "intercept": w.f64(fit.intercept),
        "data": w.list(data),
        "update.order": w.i32(fit.update_order),
    }
    return w.list(fields, {"class": w.strs(["mr.ash", "list"])})


def _rss_node(w: _Writer, arguments: dict[str, Any]) -> dict:
    kwargs = {
        name: value
        if name in ("bhat", "shat", "R", "s0", "w0", "mu1_init", "z")
        else _scalar(value)
        for name, value in arguments.items()
    }
    fit = mr_ash_rss(**kwargs)
    p, k = fit.mu1.size, fit.w0.size
    return w.list(
        {
            "varobj": w.f64(fit.varobj),
            "iter": w.i32(fit.iter),
            "ELBO": w.f64(np.array([[fit.ELBO]])),
            "w0": w.f64(fit.w0.reshape(k, 1)),
            "sigma2_e": w.f64(np.array([[fit.sigma2_e]])),
            "w1": w.f64(fit.w1),
            "sigma2_1": w.f64(fit.sigma2_1.reshape(p, 1)),
            "mu1": w.f64(fit.mu1.reshape(p, 1)),
            "beta": w.f64(fit.beta),
            "sigma2": w.f64(fit.sigma2),
            "pi": w.f64(fit.pi),
        }
    )


def output_node(w: _Writer, function: str, manifest: Mapping[str, Any], case_dir: Path) -> dict:
    """Runs one mr.ash case and encodes its value as the oracle does."""
    arguments = _arguments(manifest, case_dir)
    if function == "random_order_fresh":
        _refuse_unstable_armadillo()
        _fresh_stream(arguments.get("burn"))
        p, numiter = int(_scalar(arguments["p"])), int(_scalar(arguments["numiter"]))
        return w.i32(np.asarray(_core._arma_random_order(p, numiter)))
    if function == "univar.order":
        return w.i32(univar_order(arguments["X"], arguments["y"]) + 1)
    if function == "absolute.order":
        return w.i32(absolute_order(arguments["beta"]) + 1)
    if function == "path.order":
        return w.i32(path_order(arguments["fit"]["coefficients"]) + 1)
    if function == "mr.ash.rss":
        return _rss_node(w, arguments)
    if function == "mr_ash_fresh":
        _fresh_stream(arguments.pop("arma_burn", None))
        return _fit_node(w, mr_ash(**_fit_arguments(arguments)))
    if function == "mr_ash_predict_case":
        newx = arguments.pop("newx", None)
        kind = _scalar(arguments.pop("type", "response"))
        fit = mr_ash(**_fit_arguments(arguments))
        value = fit.predict(newx, type=kind)
        return w.null() if value is None else w.f64(value)
    fit = mr_ash(**_fit_arguments(arguments))
    if function == "mr_ash_coef_case":
        return w.f64(fit.coef())
    if function == "mr_ash_full_posterior_case":
        post = get_full_posterior(fit)
        return w.list({"phi": w.f64(post.phi), "m": w.f64(post.m), "s2": w.f64(post.s2)})
    return _fit_node(w, fit)
