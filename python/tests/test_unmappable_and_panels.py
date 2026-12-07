"""SuSiE-ash, SuSiE-inf, susie_rss_lambda factor matrices, and multi-panel reference lists."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from conftest import (
    needs_armadillo,
    needs_fits,
)

import susie_rs
from susie_rs import SusieWarning


@needs_armadillo
def test_susie_ash_returns_the_unmappable_effects(locus):
    p = locus.X.shape[1]
    for unmappable in ("ash", "ash_filter_archived"):
        fit = susie_rs.susie(locus.X, locus.y, L=5, unmappable_effects=unmappable)
        assert fit.tau2 >= 0.0
        assert fit.theta.shape == (p,)
        assert fit.ash_pi.shape == (25,)
        assert fit.omega_var is None
        assert (fit.slot_weights is not None) == (unmappable == "ash")
    Xc = np.asfortranarray(locus.X - locus.X.mean(axis=0))
    yc = locus.y - locus.y.mean()
    XtX = np.asfortranarray(Xc.T @ Xc)
    ss = susie_rs.susie_ss(XtX, Xc.T @ yc, float(yc @ yc), locus.n, L=5, unmappable_effects="ash")
    assert ss.theta.shape == (p,)
    assert ss.ash_pi.shape == (25,)


@needs_armadillo
def test_susie_rss_ash_without_n_is_refused(locus):
    with pytest.raises(NotImplementedError, match="n = 2"):
        susie_rs.susie_rss(locus.z, locus.R, unmappable_effects="ash")


def test_susie_inf_returns_the_infinitesimal_effects(locus):
    p = locus.X.shape[1]
    fit = susie_rs.susie(locus.X, locus.y, L=5, unmappable_effects="inf")
    assert fit.tau2 >= 0.0
    assert fit.theta.shape == (p,)
    assert fit.omega_var.shape == (min(locus.X.shape),)
    assert fit.XtOmegay.shape == (p,)
    assert fit.converged


def test_susie_ss_and_susie_rss_inf_drop_the_omega_caches(locus):
    p = locus.X.shape[1]
    Xc = np.asfortranarray(locus.X - locus.X.mean(axis=0))
    yc = locus.y - locus.y.mean()
    XtX = np.asfortranarray(Xc.T @ Xc)
    ss = susie_rs.susie_ss(XtX, Xc.T @ yc, float(yc @ yc), locus.n, L=5, unmappable_effects="inf")
    rss = susie_rs.susie_rss(locus.z, locus.R, locus.n, L=5, unmappable_effects="inf")
    for fit in (ss, rss):
        assert fit.theta.shape == (p,)
        assert fit.tau2 >= 0.0
        assert fit.omega_var is None and fit.XtOmegay is None


@needs_fits
@pytest.mark.parametrize(
    ("smallest", "r_tol", "fits"),
    [(-1e-6, 1e-4, True), (-1e-6, 1e-8, False), (-1e-10, 1e-12, False), (-1e-10, 1e-8, True)],
)
def test_susie_ss_checks_xtx_at_r_tol(smallest, r_tol, fits):
    # check_semi_pd(XtX, r_tol) sets eigenvalues below r_tol in size to 0 (R/susie_utils.R:379).
    # susieR 2.0.0 fits, or stops, on each of these matrices as `fits` says.
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(5, 5)))
    XtX = q @ np.diag([50.0, 40.0, 30.0, 20.0, smallest]) @ q.T
    XtX = (XtX + XtX.T) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        try:
            susie_rs.susie_ss(XtX, np.ones(5), 1000.0, 100, L=2, check_input=True, r_tol=r_tol)
            fitted = True
        except ValueError as error:
            assert str(error) == "XtX is not a positive semidefinite matrix."
            fitted = False
    assert fitted == fits


@pytest.mark.parametrize("mode", ["none", "inf"])
def test_negative_iteration_limit_is_rejected_before_convergence_warnings(locus, mode):
    with warnings.catch_warnings():
        warnings.simplefilter("error", SusieWarning)
        with pytest.raises(ValueError, match="max_iter must not be negative") as exc:
            susie_rs.susie(locus.X, locus.y, L=1, max_iter=-0.5, unmappable_effects=mode)
    assert exc.value.r_stop is False


def test_coef_of_an_inf_fit_adds_theta(locus):
    fit = susie_rs.susie(locus.X, locus.y, L=5, unmappable_effects="inf", tol=1e-8)
    sparse = (fit.alpha * fit.mu).sum(axis=0)
    expected = (sparse + fit.theta) / fit.X_column_scale_factors
    assert np.allclose(susie_rs.coef(fit)[1:], expected, rtol=1e-12, atol=0)
    assert np.any(fit.theta != 0)


def test_inf_stops_where_susier_stops(locus):
    with pytest.raises(ValueError, match="Refinement is not supported with unmappable effects"):
        susie_rs.susie(locus.X, locus.y, unmappable_effects="inf", refine=True)
    with pytest.raises(ValueError, match="'MLE' is not supported with unmappable_effects = 'inf'"):
        susie_rs.susie(locus.X, locus.y, unmappable_effects="inf", estimate_residual_method="MLE")
    with pytest.raises(ValueError, match="with estimate_residual_method = 'NIG' is not supported"):
        susie_rs.susie(locus.X, locus.y, unmappable_effects="inf", estimate_residual_method="NIG")


def test_susie_rss_lambda_runs_on_a_factor_matrix(locus):
    fit = susie_rs.susie_rss_lambda(locus.z, X=locus.X, n=locus.n, lambda_="estimate")
    assert fit.pip.shape == (locus.X.shape[1],)
    assert fit.niter >= 1


def test_susie_rss_lambda_takes_a_nested_list_as_a_matrix(locus):
    rows = susie_rs.susie_rss_lambda(locus.z, X=locus.X.tolist(), n=locus.n, lambda_=0.1)
    array = susie_rs.susie_rss_lambda(locus.z, X=locus.X, n=locus.n, lambda_=0.1)
    assert rows.pip.tobytes() == array.pip.tobytes()


@pytest.mark.parametrize("name", ["R", "X", "X-mixed"])
def test_susie_rss_lambda_stops_on_a_list_of_panels(locus, name):
    panels = {"R": [locus.R, locus.R], "X": (locus.X, locus.X), "X-mixed": [locus.X, locus.z]}[name]
    name = name.split("-")[0]
    with pytest.raises(ValueError, match=f"accepts only a single {name} matrix"):
        susie_rs.susie_rss_lambda(locus.z, n=locus.n, lambda_=0.1, **{name: panels})


def test_susie_rss_weights_a_list_of_panels(locus):
    panels = [locus.R, 0.5 * locus.R + 0.5 * np.eye(locus.R.shape[0])]
    fit = susie_rs.susie_rss(locus.z, panels, n=locus.n, L=5)
    assert fit.omega_weights.shape == (2,)
    assert fit.omega_weights.sum() == pytest.approx(1.0)
    assert len(fit.single_panel_fits) == 2
    assert all(isinstance(sub, susie_rs.SusieFit) for sub in fit.single_panel_fits)
    # The final fit is a single-panel fit, which keeps none of the joint fit's fields.
    assert fit.Z is None


def test_susie_rss_returns_the_joint_fit_of_one_panel(locus):
    fit = susie_rs.susie_rss(locus.z, [locus.R], n=locus.n, L=5)
    assert fit.omega_weights is None
    assert fit.Z.shape == fit.alpha.shape
    assert fit.X_column_scale_factors is None
    assert len(fit.single_panel_fits) == 1


def test_susie_rss_stops_on_a_panel_that_is_not_a_matrix(locus):
    with pytest.raises(ValueError, match="Each element of X list must be a numeric matrix"):
        susie_rs.susie_rss(locus.z, X=[locus.X, locus.z], n=locus.n)


@pytest.mark.parametrize(
    ("option", "cause"),
    [
        ({"estimate_residual_method": "NIG"}, '"NIG"'),
        ({"unmappable_effects": "inf"}, '"inf"'),
    ],
)
def test_susie_rss_refuses_a_list_of_panels_with(locus, option, cause):
    with pytest.raises(NotImplementedError, match=cause):
        susie_rs.susie_rss(locus.z, [locus.R, locus.R], n=locus.n, **option)


@needs_armadillo
def test_susie_rss_ash_fits_a_list_of_r_panels_and_refuses_a_list_of_x(locus):
    panels = [locus.R, 0.5 * locus.R + 0.5 * np.eye(locus.R.shape[0])]
    fit = susie_rs.susie_rss(locus.z, panels, n=locus.n, L=5, unmappable_effects="ash")
    assert fit.ash_pi.shape == (25,)
    assert fit.omega_weights.shape == (2,)
    with pytest.raises(NotImplementedError, match="requires numeric/complex"):
        susie_rs.susie_rss(locus.z, X=[locus.X, locus.X], n=locus.n, unmappable_effects="ash")
