"""Outbound fit decoding and R 1-based index conversion helpers.

``crates/susie-py/src/output.rs`` emits read-only NumPy arrays, 0-based indices, and constructed
``CredibleSets`` objects directly, and ``crates/susie-py/src/fit_io.rs`` extracts ``SusieFit``,
``SusieInit``, ``CredibleSets``, ``SerModel``, and ``SlotPrior`` attributes directly over PyO3.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ._types import SusieFit


def to_r(index: int | None) -> int:
    """A 0-based index as R's 1-based number, with None as R's 0 for no index.

    Raises:
        ValueError: ``index`` is negative, which R's numbering would read as no index.
    """
    if index is None:
        return 0
    if index < 0:
        raise ValueError(f"an index must not be negative, got {index}")
    return index + 1


def to_r_order(columns: np.ndarray) -> list[float]:
    """0-based column indices as R's 1-based float vector (for ``mr_ash`` ``update_order``)."""
    return (columns.astype(np.float64) + 1.0).tolist()


def from_r(number: float | None) -> int | None:
    """R's 1-based number as a 0-based index, with R's 0 or NA (None) as None."""
    return None if number is None or number == 0 else int(number) - 1


def decode_fit(raw: dict[str, Any]) -> SusieFit:
    """The ``SusieFit`` of the dictionary ``crates/susie-py/src/output.rs`` returns for a fit."""
    names = {}
    vectors = {}
    for field in ("pi", "X_column_scale_factors", "fitted", "pip", "z", "pve_adjustment"):
        value = raw[field]
        vectors[field] = None if value is None else value[0]
        if value is not None and value[1] is not None:
            names[field] = tuple(value[1])
    variable_names = raw["variable_names"]
    grids = raw["lbf_grid"]
    slot = raw["slot"] or {}
    slot_weights = slot.get("slot_weights")
    mixture = raw["mixture"] or {}
    panels = raw["panels"]
    single = None
    if panels is not None:
        single = tuple(None if f is None else decode_fit(f) for f in panels["single_panel_fits"])

    trace = raw["trace"]
    if trace is not None and raw["null_index"] is not None:
        # R counts predictors in p but its sparse alpha rows also include the null column.
        trace = {**trace, "meta": {**trace["meta"], "null_index": raw["null_index"]}}

    pi = vectors["pi"]
    pip = vectors["pip"]
    assert pi is not None
    assert pip is not None

    return SusieFit(
        alpha=raw["alpha"],
        mu=raw["mu"],
        mu2=raw["mu2"],
        V=raw["V"],
        KL=raw["KL"],
        lbf=raw["lbf"],
        lbf_variable=raw["lbf_variable"],
        sigma2=raw["sigma2"],
        pi=pi,
        null_index=raw["null_index"],
        Xr=raw.get("Xr"),
        XtXr=raw.get("XtXr"),
        converged=raw["converged"],
        convergence_reason=raw["convergence_reason"],
        elbo=raw["elbo"],
        niter=raw["niter"],
        X_column_scale_factors=vectors["X_column_scale_factors"],
        intercept=raw["intercept"],
        fitted=vectors["fitted"],
        sets=raw["sets"],
        pip=pip,
        z=vectors["z"],
        trace=trace,
        variable_names=None if variable_names is None else tuple(variable_names),
        names=names,
        mismatch=_mismatch_fields(raw["mismatch"]),
        R_finite_diagnostics=_diagnostics(raw["mismatch"]),
        rv=raw["rv"],
        yy_residual=raw["yy_residual"],
        lbf_grid=None if grids is None else tuple(grids),
        slot_weights=slot_weights,
        c_hat=slot_weights,
        C_hat=slot.get("C_hat"),
        a_beta=slot.get("a_beta"),
        b_beta=slot.get("b_beta"),
        a_g=slot.get("a_g"),
        b_g=slot.get("b_g"),
        tau2=raw["tau2"],
        theta=raw["theta"],
        omega_var=raw["omega_var"],
        XtOmegay=raw["XtOmegay"],
        ash_pi=raw["ash_pi"],
        omega_weights=None if panels is None else panels.get("omega_weights"),
        single_panel_fits=single,
        Z=mixture.get("Z"),
        zbar=mixture.get("zbar"),
        diag_postb2=mixture.get("diag_postb2"),
        null_weight=raw["null_weight"],
        pve_adjustment=vectors["pve_adjustment"],
    )


def r_layout(raw: Mapping[str, Any]) -> dict[str, Any]:
    """What R's object holds about a fit's layout that a ``SusieFit`` does not."""
    return {
        "r_fields": [tuple(field) for field in raw["r_fields"]],
    }


def _region(raw: Mapping[str, Any]) -> dict[str, Any]:
    region = raw["region"]
    return {} if region is None else dict(region)


def _init_record(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    init = raw["init"]
    return None if init is None else {"method": "ser", **init}


def _reference_size(raw: Mapping[str, Any]) -> float | int:
    """``R_finite_B``, an integer when R stores it as one."""
    return int(raw["R_finite_B"]) if raw["B_is_integer"] else raw["R_finite_B"]


def _mismatch_fields(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The fields ``R_mismatch`` leaves on susieR's fit itself, in R's order."""
    if raw is None or raw["lambda_bias"] is None:
        return None
    fields: dict[str, Any] = {
        "lambda_bias": raw["lambda_bias"],
        "B_corrected": raw["B_corrected"],
        "R_finite_B": _reference_size(raw),
    }
    if raw["init"] is not None and raw["init_carried"]:
        fields["R_mismatch_init"] = _init_record(raw)
    fields.update(_region(raw))
    if raw["trace"] is not None:
        fields["R_mismatch_trace"] = _mismatch_trace(raw)
    if raw["init"] is not None and not raw["init_carried"]:
        fields["R_mismatch_init"] = _init_record(raw)
    return fields


def _mismatch_trace(raw: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``R_mismatch_trace``: one row per fit of ``lambda_bias``, under susieR's names."""
    constant = {
        "R_mismatch": raw["R_mismatch"],
        "R_mismatch_method": raw["region"]["R_mismatch_method"],
    }
    b = _reference_size(raw)
    rows = []
    for row in raw["trace"]:
        head = {name: row[name] for name in ("sweep", "phase")}
        middle = {name: row[name] for name in ("lambda_bias", "B_corrected")}
        rest = {
            name: value for name, value in row.items() if name not in head and name not in middle
        }
        rows.append({**head, **constant, **middle, "B": b, **rest})
    return rows


def _diagnostics(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``fit$R_finite_diagnostics``, in R's order, with indices from 0."""
    if raw is None:
        return None
    deviation, deviation_names = raw["Rhat_diag_deviation"]
    d: dict[str, Any] = {
        "B": _reference_size(raw),
        "p": raw["p"],
        "R_frob_sq_debiased": raw["R_frob_sq_debiased"],
        "effective_rank": raw["effective_rank"],
        "r_over_B": raw["r_over_B"],
        "Rhat_diag_deviation": deviation,
    }
    if raw["lambda_bias"] is not None:
        d["lambda_bias"] = raw["lambda_bias"]
        d["B_corrected"] = raw["B_corrected"]
    d["R_mismatch"] = raw["R_mismatch"]
    if raw["per_variable_penalty"] is not None:
        d["per_variable_penalty"] = raw["per_variable_penalty"]
    region = _region(raw)
    for name in (
        "Q_art",
        "artifact_flag",
        "artifact_evaluable",
        "low_eigen_count",
        "low_eigen_fraction",
        "eig_delta",
        "mode_label",
        "R_mismatch_method",
    ):
        if name in region:
            d[name] = region[name]
    if raw["trace"] is not None:
        d["R_mismatch_trace"] = _mismatch_trace(raw)
    if raw["init"] is not None:
        d["R_mismatch_init"] = _init_record(raw)
    if raw["ser_model"] is not None:
        d["ser_model"] = raw["ser_model"]
    bf = raw["bf_attenuation"]
    if bf is not None:
        d["bf_attenuation"] = {
            "variant_max": bf["variant_max"],
            "variant_component": list(bf["variant_component"]),
            "variant_label": list(bf["variant_label"]),
            "cs_max": bf["cs_max"],
            "cs_weighted": bf["cs_weighted"],
            "cs_label": list(bf["cs_label"]),
            "cs_top_variable": list(bf["cs_top_variable"]),
            "cs_top_attenuation": bf["cs_top_attenuation"],
            "threshold": bf["threshold"],
            "set_names": tuple(raw["set_names"]),
        }
        d["R_sensitivity_flag"] = bf["flag"]
    d["R_reliability_flag"] = raw["R_reliability_flag"]
    # susie_rss adds SER_fallback; a single-panel fit of a list of panels has none.
    if raw["SER_fallback"]:
        d["SER_fallback"] = raw["R_reliability_flag"]
    d["names"] = {"Rhat_diag_deviation": tuple(deviation_names)} if deviation_names else {}
    return d
