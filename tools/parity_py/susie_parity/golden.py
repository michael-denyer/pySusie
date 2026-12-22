"""Canonical golden-case reader, writer, argument decoder, and fit-entry inference."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pysusie import _codec
from pysusie._fit import _PYTHON_NAME, susie, susie_rss, susie_rss_lambda, susie_ss
from pysusie._ld import LD
from pysusie._slot_prior import slot_prior_betabinom, slot_prior_poisson
from pysusie._types import CredibleSets, Eigen, Named, RssControl, SlotPrior, SusieFit, SusieInit

_RENAMED = _PYTHON_NAME
_DTYPES = {"f64": "<f8", "i32": "<i4", "lgl": "<i4"}
_NA_INTEGER = -(2**31)

_INITS = {"model_init", "s_init"}
_MATRICES = {"X", "XtX", "R"}
_VECTORS = {
    "y",
    "Y",
    "z",
    "bhat",
    "shat",
    "Xty",
    "prior_weights",
    "predictor_weights",
    "maf",
    "X_colmeans",
    "scaled_prior_variance",
    "prior_variance_grid",
    "mixture_weights",
    "c_hat_init",
    "X_i",
    "X_p",
    "X_x",
    "X_dim",
}

# Turns a matrix argument into another layout of the same values, for the layout lane.
Transform = Callable[[str, np.ndarray], np.ndarray]


class NotExposed(Exception):
    """The case calls something the Python package has no entry point for."""


def infer_fit_entry(arguments: Mapping[str, Any]) -> Callable[..., Any]:
    """Infer the SuSiE fit function from a case's argument keys."""
    if {"X", "y"} <= arguments.keys():
        return susie
    if "XtX" in arguments:
        return susie_ss
    return susie_rss


def _attrs(node: Mapping[str, Any]) -> dict[str, Any]:
    attrs = node.get("attrs")
    return {} if attrs is None else dict(zip(attrs["names"], attrs["items"], strict=True))


def _strings(node: Mapping[str, Any] | None) -> list[str] | None:
    if node is None or node["kind"] == "null":
        return None
    return list(node["values"])


def _leaf(node: Mapping[str, Any], case_dir: Path) -> np.ndarray:
    data = np.fromfile(case_dir / node["file"], dtype=_DTYPES[node["kind"]])
    return data.reshape(node["shape"], order="F")


def _fields(node: Mapping[str, Any]) -> dict[str, Any]:
    return dict(zip(node.get("names") or [], node["items"], strict=False))


def _class(node: Mapping[str, Any]) -> list[str]:
    cls = _attrs(node).get("class")
    return [] if cls is None else list(cls["values"])


def _init(node: Mapping[str, Any], case_dir: Path) -> SusieInit:
    """A `susie` object given as `model_init`: the fields a fit reads from it."""
    fields = _fields(node)

    def leaf(field: str) -> np.ndarray | None:
        return _leaf(fields[field], case_dir) if field in fields else None

    sigma2 = leaf("sigma2")
    return SusieInit(
        alpha=leaf("alpha"),
        mu=leaf("mu"),
        mu2=leaf("mu2"),
        V=leaf("V"),
        sigma2=None if sigma2 is None else sigma2.item(),
        pi=leaf("pi"),
        R_finite_diagnostics=_init_diagnostics(fields.get("R_finite_diagnostics"), case_dir),
    )


def _init_diagnostics(node: Mapping[str, Any] | None, case_dir: Path) -> dict[str, Any] | None:
    """The diagnostics a `model_init` carries, as a fit of the package holds them."""
    if node is None:
        return None
    given = _fields(node)
    out: dict[str, Any] = {}
    if "R_mismatch_init" in given:
        init = _fields(given["R_mismatch_init"])
        (flag,) = _leaf(init["artifact_flag"], case_dir).tolist()
        out["R_mismatch_init"] = {
            "method": "ser",
            "ld_coherence": _leaf(init["ld_coherence"], case_dir).item(),
            "lambda_bias": _leaf(init["lambda_bias"], case_dir).item(),
            "Q_art": _leaf(init["Q_art"], case_dir).item(),
            "artifact_flag": None if flag == _NA_INTEGER else bool(flag),
        }
    if "ser_model" in given:
        out["ser_model"] = _init_ser_model(_fields(given["ser_model"]), case_dir)
    return out


def _colnames(node: Mapping[str, Any]) -> tuple[str, ...] | None:
    dimnames = _attrs(node).get("dimnames")
    if dimnames is None:
        return None
    cols = _strings(dimnames["items"][1])
    return None if cols is None else tuple(cols)


def sets_of(node: Mapping[str, Any] | None, case_dir: Path) -> CredibleSets | None:
    """``fit$sets`` as the package holds it, with each set's effect read from its name."""
    columns = ("min.abs.corr", "mean.abs.corr", "median.abs.corr")
    if node is None or node["kind"] == "null":
        return None
    fields = _fields(node)
    requested = float(_leaf(fields["requested_coverage"], case_dir).ravel()[0].item())
    cs = fields.get("cs")
    if cs is None or cs["kind"] == "null":
        return CredibleSets(None, None, None, None, requested, columns)
    purity_node = fields.get("purity")
    purity = None
    if purity_node is not None and purity_node["kind"] != "null":
        columns = tuple(purity_node["names"])
        purity = np.asfortranarray(
            np.column_stack([_leaf(c, case_dir) for c in purity_node["items"]])
        )
    return CredibleSets(
        cs=tuple(_leaf(v, case_dir).astype(np.int64) - 1 for v in cs["items"]),
        purity=purity,
        cs_index=np.array([int(name[1:]) - 1 for name in cs["names"]], dtype=np.int64),
        coverage=_leaf(fields["coverage"], case_dir),
        requested_coverage=requested,
        purity_columns=columns,
    )


def fit_of(node: Mapping[str, Any], case_dir: Path) -> SusieFit | dict:
    """A fitted ``susie`` object of a case's inputs as a :class:`SusieFit`."""
    if "susie" not in _class(node) or node["kind"] != "list":
        return {"not": "a susie fit"}
    fields = _fields(node)

    def leaf(name: str) -> np.ndarray | None:
        f = fields.get(name)
        return None if f is None or f["kind"] == "null" else _leaf(f, case_dir)

    def scalar(name: str, default: Any = None) -> Any:
        value = leaf(name)
        return default if value is None else value.ravel()[0].item()

    alpha = leaf("alpha")
    null_index = scalar("null_index", 0)
    niter = scalar("niter", 0)
    names = None
    for field in ("lbf_variable", "alpha"):
        if fields.get(field) is not None:
            names = _colnames(fields[field]) or names
    empty = np.zeros(0)
    return SusieFit(
        alpha=alpha,
        mu=leaf("mu") if leaf("mu") is not None else np.zeros_like(alpha),
        mu2=leaf("mu2") if leaf("mu2") is not None else np.zeros_like(alpha),
        V=leaf("V"),
        KL=leaf("KL") if leaf("KL") is not None else empty,
        lbf=leaf("lbf") if leaf("lbf") is not None else empty,
        lbf_variable=leaf("lbf_variable"),
        sigma2=scalar("sigma2", float("nan")),
        pi=leaf("pi"),
        null_index=_codec.from_r(null_index),
        Xr=leaf("Xr"),
        XtXr=leaf("XtXr"),
        converged=bool(scalar("converged", True)),
        convergence_reason=None,
        elbo=leaf("elbo") if leaf("elbo") is not None else empty,
        niter=None if niter == _NA_INTEGER else int(niter),
        X_column_scale_factors=leaf("X_column_scale_factors"),
        intercept=scalar("intercept"),
        fitted=leaf("fitted"),
        sets=sets_of(fields.get("sets"), case_dir),
        pip=leaf("pip") if leaf("pip") is not None else empty,
        z=None,
        trace=None,
        variable_names=names,
        names={},
        slot_weights=leaf("slot_weights"),
    )


def _init_ser_model(ser: Mapping[str, Any], case_dir: Path) -> dict[str, Any]:
    def leaf(field: str) -> np.ndarray:
        return _leaf(ser[field], case_dir)

    def names(field: str) -> tuple[str, ...] | None:
        kept = _strings(_attrs(ser[field]).get("names"))
        return None if kept is None else tuple(kept)

    (null_index,) = leaf("null_index").tolist()
    return {
        "alpha": leaf("alpha"),
        "mu": leaf("mu"),
        "mu2": leaf("mu2"),
        "lbf": leaf("lbf").item(),
        "lbf_variable": leaf("lbf_variable"),
        "V": leaf("V").item(),
        "KL": leaf("KL").item(),
        "sigma2": leaf("sigma2").item(),
        "pi": leaf("pi"),
        "null_index": _codec.from_r(null_index),
        "null_index_is_integer": ser["null_index"]["kind"] == "i32",
        "z": leaf("z"),
        "sets": sets_of(ser.get("sets"), case_dir),
        "variable_names": _colnames(ser["alpha"]),
        "names": {name: kept for name, kept in (("pi", names("pi")), ("z", names("z"))) if kept},
    }


def _slot_prior(node: Mapping[str, Any], case_dir: Path) -> SlotPrior:
    """A `slot_prior` object, rebuilt through the package's constructor from what it records."""
    (kind, _) = _attrs(node)["class"]["values"]
    fields = {
        key: _argument(key, item, case_dir)
        for key, item in zip(node["names"], node["items"], strict=True)
    }
    common = {
        "c_hat_init": fields["c_hat_init"],
        "skip_threshold_multiplier": fields["skip_threshold_multiplier"],
    }
    if kind == "slot_prior_betabinom":
        if fields["ab_was_default"]:
            return slot_prior_betabinom(**common)
        return slot_prior_betabinom(fields["a_beta"], fields["b_beta"], **common)
    nu = None if fields["nu_was_default"] else fields["nu"]
    return slot_prior_poisson(fields["C"], nu, fields["update_schedule"], **common)


def _argument(
    name: str, node: Mapping[str, Any], case_dir: Path, transform: Transform | None = None
) -> Any:
    """One argument of the call, as a Python user would pass it."""
    kind = node["kind"]
    if name in _INITS and kind == "list":
        return _init(node, case_dir)
    if name == "slot_prior" and kind == "list":
        return _slot_prior(node, case_dir)
    attrs = _attrs(node)
    if name in ("R", "X") and kind == "list":
        if not attrs:
            return [_argument(name, item, case_dir, transform) for item in node["items"]]
        if "row.names" in attrs:
            raise NotExposed(f"{name} as a data frame, which Python passes as a matrix")
    scaled = {"scaled:center", "scaled:scale"} if name in ("X", "y") else set()
    carried = {"eigen"} if name == "R" else set()
    allowed = {"names", "dimnames"} | scaled | carried
    if set(attrs) - allowed:
        raise ValueError(f"{name} carries attributes the harness does not pass: {sorted(attrs)}")
    if kind == "null":
        return None
    if kind == "list":
        items = zip(node["names"], node["items"], strict=True)
        return {key: _argument(key, item, case_dir) for key, item in items}
    if kind == "str":
        if name in ("X_rownames", "X_colnames"):
            return list(node["values"])
        (value,) = node["values"]
        return value
    data = _leaf(node, case_dir)
    if kind == "lgl":
        (value,) = data.tolist()
        if value == _NA_INTEGER:
            raise ValueError(f"{name} is a logical NA, which Python cannot pass")
        return bool(value)
    if name in _MATRICES or data.ndim == 2:
        if transform is not None and name in _MATRICES:
            data = transform(name, data)
        rows, cols = (None, None)
        if "dimnames" in attrs:
            rows, cols = (_strings(item) for item in attrs["dimnames"]["items"])
        matrix = (
            data if rows is None and cols is None else Named(data, rownames=rows, colnames=cols)
        )
        if "eigen" in attrs:
            given = dict(zip(attrs["eigen"]["names"], attrs["eigen"]["items"], strict=True))
            eigen = Eigen(_leaf(given["values"], case_dir), _leaf(given["vectors"], case_dir))
            return LD(matrix, eigen=eigen)
        return matrix
    if name == "R_finite" and data.size != 1:
        return data.tolist()
    if name in _VECTORS:
        names = _strings(attrs.get("names"))
        return data if names is None else Named(data, names=names)
    (value,) = data.tolist()
    return value


def _arguments(
    manifest: Mapping[str, Any], case_dir: Path, transform: Transform | None = None
) -> dict[str, Any]:
    inputs = manifest["inputs"]
    arguments = {}
    for name, node in zip(inputs.get("names") or (), inputs["items"], strict=True):
        arguments[_RENAMED.get(name, name)] = _argument(name, node, case_dir, transform)
    if arguments.get("init_only") or "init_only = TRUE" in manifest["call"]:
        raise NotExposed(
            "init_only = TRUE returns PreparedSusie without the private R constructor layout"
        )
    if "control" in arguments:
        arguments["control"] = RssControl(**arguments["control"])
    return arguments


def fit_arguments_from_node(node: Mapping[str, Any], case_dir: Path) -> tuple[Any, dict[str, Any]]:
    """The fit function and arguments of one trait of `outcome_case`, as `fit_from` picks."""
    arguments = {
        _RENAMED.get(name, name): _argument(name, item, case_dir)
        for name, item in zip(node["names"], node["items"], strict=True)
    }
    fit_fn = arguments.pop("fit_fn", None)
    if fit_fn == "susie_rss_lambda":
        return susie_rss_lambda, arguments
    if fit_fn is not None:
        raise ValueError(f"fit_fn {fit_fn} is not one the harness runs")
    return infer_fit_entry(arguments), arguments


class _Writer:
    """Writes leaves into an actual case directory and returns their manifest nodes."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.count = 0

    def _leaf(self, kind: str, values: Any, attrs: Mapping[str, dict] | None = None) -> dict:
        array = np.asarray(np.atleast_1d(values), dtype=_DTYPES[kind])
        self.count += 1
        file = f"actual-{self.count:04d}.{kind}"
        array.ravel(order="F").tofile(self.directory / file)
        node = {"kind": kind, "shape": list(array.shape), "file": file}
        return self.with_attrs(node, attrs)

    def with_attrs(self, node: dict, attrs: Mapping[str, dict] | None) -> dict:
        if attrs:
            node["attrs"] = self.list(attrs)
        return node

    def f64(self, values: Any, attrs: Mapping[str, dict] | None = None) -> dict:
        return self._leaf("f64", values, attrs)

    def i32(self, values: Any) -> dict:
        return self._leaf("i32", values)

    def lgl(self, values: Any) -> dict:
        return self._leaf("lgl", values)

    def strs(self, values: Sequence[str | None]) -> dict:
        return {"kind": "str", "shape": [len(values)], "values": list(values)}

    def null(self) -> dict:
        return {"kind": "null"}

    def list(self, fields: Mapping[str, dict], attrs: Mapping[str, dict] | None = None) -> dict:
        node = {"kind": "list", "names": list(fields), "items": list(fields.values())}
        return self.with_attrs(node, attrs)

    def unnamed(self, items: Sequence[dict]) -> dict:
        return {"kind": "list", "names": None, "items": list(items)}

    def named_vector(self, values: np.ndarray, names: Sequence[str] | None) -> dict:
        return self.f64(values, None if names is None else {"names": self.strs(names)})

    def data_frame(self, columns: Mapping[str, dict], row_names: dict) -> dict:
        attrs = {"row.names": row_names, "class": self.strs(["data.frame"])}
        return self.list(columns, attrs)


def _sets_node(w: _Writer, fit: Any) -> dict:
    sets = fit.sets
    requested = w.f64(sets.requested_coverage)
    if sets.cs is None:
        return w.list({"cs": w.null(), "coverage": w.null(), "requested_coverage": requested})
    names = sets.names
    cs = w.list(
        {name: w.i32(variables + 1) for name, variables in zip(names, sets.cs, strict=True)}
    )
    coverage = w.f64(sets.coverage)
    if sets.purity is None:
        return w.list({"cs": cs, "coverage": coverage, "requested_coverage": requested})
    columns = {column: w.f64(sets.purity[:, k]) for k, column in enumerate(sets.purity_columns)}
    return w.list(
        {
            "cs": cs,
            "purity": w.data_frame(columns, w.strs(names)),
            "cs_index": w.i32(sets.cs_index + 1),
            "coverage": coverage,
            "requested_coverage": requested,
        }
    )


def _stored_node(w: _Writer, value: Any) -> dict:
    """A field the slot-prior constructor stores as given."""
    if value is None:
        return w.null()
    values = value if isinstance(value, tuple) else (value,)
    if values and all(isinstance(v, str) for v in values):
        return w.strs(list(values))
    return w.f64(np.array(values))


def _slot_prior_node(w: _Writer, prior: SlotPrior) -> dict:
    """The prior as the oracle encodes R's object."""
    if prior.family == "betabinom":
        fields = {
            "a_beta": w.f64(prior.a_beta),
            "b_beta": w.f64(prior.b_beta),
            "ab_was_default": w.lgl(int(prior.ab_was_default)),
        }
    else:
        fields = {
            "C": w.f64(prior.C),
            "nu": w.f64(prior.nu),
            "nu_was_default": w.lgl(int(prior.nu_was_default)),
        }
    fields["update_schedule"] = w.strs([prior.update_schedule])
    fields["c_hat_init"] = _stored_node(w, prior.c_hat_init)
    fields["skip_threshold_multiplier"] = _stored_node(w, prior.skip_threshold_multiplier)
    return w.list(fields, {"class": w.strs([f"slot_prior_{prior.family}", "slot_prior"])})


def _error_node(w: _Writer, text: str) -> dict:
    first = "subscriptOutOfBoundsError" if text == "subscript out of bounds" else "simpleError"
    classes = w.strs([first, "error", "condition"])
    return w.list({"message": w.strs([text])}, {"class": classes})


def _flip_bit(node: Mapping[str, Any], field: str, directory: Path) -> None:
    """Flip the lowest bit of one double of an output field, for a negative control."""
    if node.get("kind") == "f64":
        leaf = node
    else:
        leaf = dict(zip(node["names"], node["items"], strict=True)).get(field)
    while leaf is not None and leaf.get("kind") == "list":
        leaf = next((item for item in leaf["items"] if item.get("kind") in ("f64", "list")), None)
    if leaf is None or leaf.get("kind") != "f64":
        raise ValueError(f"the output has no double field named {field}")
    path = directory / leaf["file"]
    bits = np.fromfile(path, dtype="<u8")
    bits[min(7, bits.size - 1)] ^= np.uint64(1)
    bits.tofile(path)
