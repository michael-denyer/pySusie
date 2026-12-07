"""Single-effect regression (susie_ser) API, options, getters, and errors."""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest
from conftest import (
    assert_same_fit,
    needs_fits,
    same_bits,
)

import susie_rs


@needs_fits
def test_susie_ser_fits_summary_statistics_and_matches_single_effect_rss(locus, caplog):
    p = locus.z.size
    with caplog.at_level(logging.INFO, logger="susie_rs"):
        fit_z = susie_rs.susie_ser(z=locus.z)
    assert fit_z.niter == 1 and fit_z.converged is True
    assert math.isnan(fit_z.intercept)
    assert fit_z.null_index is None and fit_z.null_weight is None
    assert fit_z.pve_adjustment is None
    assert fit_z.alpha.shape == (1, p) and fit_z.alpha.flags.f_contiguous
    assert not fit_z.alpha.flags.writeable and not fit_z.pip.flags.writeable
    assert fit_z.sets is not None and fit_z.sets.purity is None
    assert any("Maller et al. 2012" in r.getMessage() for r in caplog.records)

    # With n, susie_ser applies the same PVE adjustment as susie_rss(L = 1, R = I).
    fit_n = susie_rs.susie_ser(z=locus.z, n=locus.n, coverage=None)
    assert fit_n.pve_adjustment is not None and fit_n.pve_adjustment.shape == (p,)
    assert fit_n.sets is None
    rss_l1 = susie_rs.susie_rss(locus.z, np.eye(p, order="F"), n=locus.n, L=1)
    assert same_bits(fit_n.alpha, rss_l1.alpha)
    assert same_bits(fit_n.pip, rss_l1.pip)
    assert same_bits(fit_n.V, rss_l1.V)
    assert same_bits(fit_n.lbf, rss_l1.lbf)

    # coverage=None emits no no-LD hint.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="susie_rs"):
        susie_rs.susie_ser(z=locus.z, coverage=None)
    assert caplog.records == []


@needs_fits
def test_susie_ser_options_bhat_shat_names_and_getters(locus):
    uni = susie_rs.univariate_regression(locus.X, locus.y)
    var_y = float(np.var(locus.y, ddof=1))
    p = locus.X.shape[1]
    names = [f"v{j}" for j in range(p)]

    fit_bs = susie_rs.susie_ser(
        bhat=susie_rs.Named(uni.betahat, names=names),
        shat=uni.sebetahat,
        n=locus.n,
        var_y=var_y,
    )
    assert fit_bs.variable_names == tuple(names)
    assert fit_bs.names["pip"] == tuple(names)
    assert fit_bs.names["z"] == tuple(names)
    assert fit_bs.names["pve_adjustment"] == tuple(names)
    assert fit_bs.sigma2 == pytest.approx(var_y)
    # Getters work directly on a susie_ser fit, including purity-filtered CS with Xcorr=R.
    coef_bs = susie_rs.coef(fit_bs)
    assert coef_bs.shape == (p + 1,) and coef_bs[0] == 0.0
    assert same_bits(coef_bs[1:], (fit_bs.alpha[0] * fit_bs.mu[0]) / fit_bs.X_column_scale_factors)
    assert same_bits(susie_rs.susie_get_pip(fit_bs), fit_bs.pip)
    cs_with_ld = susie_rs.susie_get_cs(fit_bs, Xcorr=locus.R)
    assert cs_with_ld.purity is not None

    # Scalar shat broadcasts to bhat's length; named scalar shat names X_column_scale_factors.
    scalar = susie_rs.susie_ser(bhat=uni.betahat, shat=1.0)
    vec = susie_rs.susie_ser(bhat=uni.betahat, shat=np.ones(p))
    assert_same_fit(scalar, vec)
    named_shat = susie_rs.susie_ser(
        bhat=[0.1, 6.0],
        shat=susie_rs.Named([1.0], names=["se1"]),
        n=100,
        var_y=2.0,
        null_weight=0.1,
        coverage=None,
    )
    assert named_shat.variable_names is None
    assert named_shat.names["X_column_scale_factors"] == ("se1", "se1", "")
    assert named_shat.names["z"] == ("se1", "se1")

    # All-empty names leave variable_names None.
    empty_names = susie_rs.susie_ser(z=susie_rs.Named(locus.z, names=[""] * p), coverage=None)
    assert empty_names.variable_names is None

    # Missing z entries are zeroed out; null_weight=None matches null_weight=0.
    z_nan = np.array([0.1, np.nan, 6.0, -0.2])
    z_zero = np.array([0.1, 0.0, 6.0, -0.2])
    assert_same_fit(
        susie_rs.susie_ser(z=z_nan, coverage=None),
        susie_rs.susie_ser(z=z_zero, coverage=None),
    )
    assert_same_fit(
        susie_rs.susie_ser(z=locus.z, null_weight=None, coverage=None),
        susie_rs.susie_ser(z=locus.z, null_weight=0.0, coverage=None),
    )

    # fit_loci supports susie_ser and matches serial fits bit for bit.
    batched = susie_rs.fit_loci(
        susie_rs.susie_ser,
        [{"z": locus.z, "coverage": None}, {"z": locus.z, "n": locus.n, "coverage": None}],
        n_threads=2,
    )
    assert_same_fit(batched[0], susie_rs.susie_ser(z=locus.z, coverage=None))
    assert_same_fit(batched[1], susie_rs.susie_ser(z=locus.z, n=locus.n, coverage=None))

    # null_weight appends a null column; prior_weights, simple, check_null_threshold, ethres.
    with_null = susie_rs.susie_ser(
        z=susie_rs.Named(locus.z, names=names), null_weight=0.1, coverage=None
    )
    assert with_null.null_index == p and with_null.null_weight == 0.1
    assert with_null.alpha.shape == (1, p + 1)
    assert with_null.variable_names == (*names, "null")
    assert with_null.names["pip"] == tuple(names)

    pw = np.arange(1, p + 1, dtype=float)
    weighted = susie_rs.susie_ser(z=locus.z, prior_weights=pw / pw.sum(), coverage=None)
    assert not same_bits(weighted.alpha, susie_rs.susie_ser(z=locus.z, coverage=None).alpha)
    tied_w = susie_rs.susie_ser(z=[3.0, 3.0, 0.0], prior_weights=[0.1, 0.8, 0.1], coverage=None)
    assert tied_w.pip[1] > tied_w.pip[0]

    simple = susie_rs.susie_ser(
        z=locus.z, prior_variance=10.0, estimate_prior_method="simple", coverage=None
    )
    assert simple.V[0] == 10.0

    null_fit = susie_rs.susie_ser(z=locus.z, check_null_threshold=1e6, coverage=None)
    assert null_fit.V[0] == 0.0
    assert np.all(null_fit.pip == 0.0)

    diffuse = susie_rs.susie_ser(z=np.full(5, 2.0), ethres=2.0)
    assert diffuse.sets is not None and diffuse.sets.cs is None


@needs_fits
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Please provide either z or (bhat, shat)."),
        (
            {"z": [1.0, 2.0], "bhat": [1.0, 2.0], "shat": 1.0},
            "Please provide either z or (bhat, shat), but not both.",
        ),
        (
            {"z": [1.0, 2.0], "estimate_prior_method": "EM"},
            "'arg' should be one of “optim”, “simple”",
        ),
        ({"z": [1.0, 2.0], "n": 1}, "n must be a single number greater than 1."),
        ({"z": [1.0, 2.0], "var_y": 0}, "var_y must be a single positive finite numeric."),
        (
            {"z": [1.0, 2.0], "prior_variance": -1},
            "prior_variance must be a single positive finite numeric.",
        ),
        (
            {"z": [1.0, 2.0], "scaled_prior_variance": 0},
            "scaled_prior_variance must be a single positive finite numeric.",
        ),
        ({"z": [1.0, np.inf]}, "z contains infinite values."),
        ({"bhat": [1.0, np.inf], "shat": [1.0, 1.0]}, "bhat and shat must be finite."),
        ({"bhat": [1.0, np.nan], "shat": [1.0, 1.0]}, "bhat, shat cannot have missing values."),
        ({"bhat": [1.0, 2.0]}, "Please provide either z or (bhat, shat)."),
        (
            {"bhat": [1.0, 2.0], "shat": [1.0, 2.0, 3.0]},
            "The lengths of bhat and shat do not agree.",
        ),
        ({"bhat": [1.0, 2.0], "shat": [1.0, 0.0]}, "shat cannot have zero or negative elements."),
        ({"z": []}, "Input vector z should have at least one element."),
        ({"z": [1.0, 2.0], "null_weight": 1.0}, "Null weight must be between 0 and 1."),
        (
            {"z": [1.0, 2.0], "coverage": 1.0},
            "coverage must be NULL or a single number between 0 and 1.",
        ),
        (
            {"z": [1.0, 2.0], "check_null_threshold": -1.0},
            "check_null_threshold must be a single nonnegative finite numeric.",
        ),
        (
            {"z": [1.0, 2.0], "prior_tol": -1.0},
            "prior_tol must be a single nonnegative finite numeric.",
        ),
    ],
)
def test_susie_ser_errors_match_susier(kwargs, message):
    with pytest.raises(ValueError) as raised:
        susie_rs.susie_ser(**kwargs)
    assert str(raised.value) == message
    assert raised.value.r_stop is True
