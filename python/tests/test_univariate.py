"""The univariate regression and sufficient-statistics helpers: ``univariate_regression``,
``calc_z``, ``compute_marginal_bhat_shat`` and ``compute_suff_stat``."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    assert_same_fit,
    flipped,
    lands_in,
    needs_fits,
    needs_linux_fixtures,
    same_bits,
)

import susie_parity as parity
import susie_rs
from susie_rs import SusieWarning

HELPER_SIGNATURES = {
    susie_rs.univariate_regression: (
        ["X", "y", "Z", "center", "scale", "return_residuals", "method"],
        {
            "Z": None,
            "center": True,
            "scale": False,
            "return_residuals": False,
            "method": "lmfit",
        },
    ),
    susie_rs.calc_z: (
        ["X", "Y", "center", "scale"],
        {"center": False, "scale": False},
    ),
    susie_rs.compute_marginal_bhat_shat: (
        ["X", "Y", "predictor_weights", "sigma2"],
        {"predictor_weights": None, "sigma2": None},
    ),
    susie_rs.compute_suff_stat: (
        ["X", "y", "standardize"],
        {"standardize": False},
    ),
}


@pytest.mark.parametrize("function", list(HELPER_SIGNATURES), ids=lambda f: f.__name__)
def test_helper_signatures_match_susier(function):
    expected_names, expected_defaults = HELPER_SIGNATURES[function]
    params = inspect.signature(function).parameters
    assert list(params) == expected_names
    defaults = {
        name: p.default for name, p in params.items() if p.default is not inspect.Parameter.empty
    }
    assert defaults == expected_defaults


@needs_fits
def test_univariate_regression_options_layouts_and_fallback(locus):
    n, p = locus.X.shape
    base = susie_rs.univariate_regression(locus.X, locus.y)
    assert base.betahat.shape == (p,) and base.sebetahat.shape == (p,)
    assert not base.betahat.flags.writeable and not base.sebetahat.flags.writeable
    assert base.residuals is None

    # C-ordered and float32/list inputs give identical bits to their widened Fortran counterpart.
    c_out = susie_rs.univariate_regression(np.ascontiguousarray(locus.X), locus.y.tolist())
    assert same_bits(base.betahat, c_out.betahat)
    assert same_bits(base.sebetahat, c_out.sebetahat)

    # sumstats method agrees closely with lmfit and accepts unique prefixes as in R.
    ss = susie_rs.univariate_regression(locus.X, locus.y, method="sumstats")
    ss_prefix = susie_rs.univariate_regression(locus.X, locus.y, method="sum")
    assert same_bits(ss.betahat, ss_prefix.betahat)
    assert same_bits(ss.sebetahat, ss_prefix.sebetahat)
    assert np.allclose(ss.betahat, base.betahat, rtol=1e-12)
    assert np.allclose(ss.sebetahat, base.sebetahat, rtol=1e-12)

    # Covariates Z with return_residuals keep vector vs column-matrix shape of y.
    z_cov = np.random.default_rng(7).normal(size=(n, 2))
    with_res = susie_rs.univariate_regression(locus.X, locus.y, Z=z_cov, return_residuals=True)
    assert with_res.residuals is not None and with_res.residuals.shape == (n,)
    assert not with_res.residuals.flags.writeable
    col_res = susie_rs.univariate_regression(
        locus.X, locus.y.reshape(-1, 1), Z=z_cov, return_residuals=True
    )
    assert col_res.residuals is not None and col_res.residuals.shape == (n, 1)
    assert same_bits(with_res.residuals, col_res.residuals[:, 0])

    # Constant column triggers fallback + zero-variance warning.
    x_const = locus.X.copy(order="F")
    x_const[:, 2] = 3.5
    with pytest.warns(SusieWarning, match="Column 3 has zero variance after centering/scaling"):
        const_out = susie_rs.univariate_regression(x_const, locus.y)
    assert const_out.betahat[2] == 0.0 and const_out.sebetahat[2] == 0.0

    # return_residuals=True without Z returns residuals=None.
    no_z_res = susie_rs.univariate_regression(locus.X, locus.y, return_residuals=True)
    assert no_z_res.residuals is None

    # Missing values in y drop their rows.
    y_na = locus.y.copy()
    y_na[0] = np.nan
    na_out = susie_rs.univariate_regression(locus.X, y_na)
    drop_out = susie_rs.univariate_regression(locus.X[1:], locus.y[1:])
    assert same_bits(na_out.betahat, drop_out.betahat)
    assert same_bits(na_out.sebetahat, drop_out.sebetahat)

    # Masked entries in X encode R NA_real_ (dropped via na.omit), distinct from IEEE NaN (zeroed).
    x_masked = np.ma.masked_array(locus.X.copy(order="F"), mask=False)
    x_masked.mask[0, 1] = True
    x_nan = locus.X.copy(order="F")
    x_nan[0, 1] = np.nan
    masked_out = susie_rs.univariate_regression(x_masked, locus.y, center=False, scale=False)
    nan_out = susie_rs.univariate_regression(x_nan, locus.y, center=False, scale=False)
    drop_col1 = susie_rs.univariate_regression(
        locus.X[1:, 1:2], locus.y[1:], center=False, scale=False
    )
    assert same_bits(masked_out.betahat[1:2], drop_col1.betahat)
    assert same_bits(masked_out.sebetahat[1:2], drop_col1.sebetahat)
    assert not same_bits(masked_out.betahat[1:2], nan_out.betahat[1:2])

    # calc_z preserves the same NA_real_ handling for masked X.
    z_masked = susie_rs.calc_z(x_masked, locus.y, center=False, scale=False)
    assert same_bits(z_masked, masked_out.betahat / masked_out.sebetahat)

    # An all-masked column in X stops with R's "0 (non-NA) cases", not zero-variance fallback.
    x_all_masked = np.ma.masked_array(locus.X.copy(order="F"), mask=False)
    x_all_masked.mask[:, 0] = True
    with pytest.raises(ValueError, match="0 \\(non-NA\\) cases") as err:
        susie_rs.univariate_regression(x_all_masked, locus.y)
    assert err.value.r_stop is True

    # Result dataclasses are frozen.
    with pytest.raises(AttributeError):
        base.betahat = np.zeros(p)  # type: ignore[misc]


@needs_fits
def test_calc_z_vector_and_matrix_y(locus):
    p = locus.X.shape[1]
    z_vec = susie_rs.calc_z(locus.X, locus.y)
    uni = susie_rs.univariate_regression(locus.X, locus.y, center=False, scale=False)
    assert z_vec.shape == (p,) and not z_vec.flags.writeable
    assert same_bits(z_vec, uni.betahat / uni.sebetahat)

    y_mat = np.column_stack([locus.y, locus.y[::-1]])
    z_mat = susie_rs.calc_z(locus.X, y_mat, center=True, scale=True)
    assert z_mat.shape == (p, 2) and z_mat.flags.f_contiguous and not z_mat.flags.writeable
    assert same_bits(z_mat[:, 0], susie_rs.calc_z(locus.X, locus.y, center=True, scale=True))
    assert same_bits(z_mat[:, 1], susie_rs.calc_z(locus.X, locus.y[::-1], center=True, scale=True))


@needs_fits
def test_compute_marginal_bhat_shat(locus):
    p = locus.X.shape[1]
    xc = np.asfortranarray(locus.X - locus.X.mean(axis=0))
    m_vec = susie_rs.compute_marginal_bhat_shat(xc, locus.y)
    assert m_vec.Bhat.shape == (p, 1) and m_vec.Shat.shape == (p, 1)
    assert m_vec.Bhat.flags.f_contiguous and not m_vec.Bhat.flags.writeable
    assert m_vec.Shat.flags.f_contiguous and not m_vec.Shat.flags.writeable

    y_mat = np.column_stack([locus.y, -locus.y])
    m_mat = susie_rs.compute_marginal_bhat_shat(xc, y_mat)
    assert m_mat.Bhat.shape == (p, 2) and m_mat.Shat.shape == (p, 2)
    assert same_bits(m_mat.Bhat[:, 0], m_vec.Bhat[:, 0])
    assert same_bits(m_mat.Shat[:, 0], m_vec.Shat[:, 0])

    pw = 2.5 * np.sum(xc * xc, axis=0)
    m_sig = susie_rs.compute_marginal_bhat_shat(xc, y_mat, predictor_weights=pw, sigma2=0.5)
    assert same_bits(m_sig.Shat[:, 0], np.sqrt(0.5 / pw))
    assert same_bits(m_sig.Shat[:, 0], m_sig.Shat[:, 1])
    assert np.allclose(m_sig.Bhat, m_mat.Bhat / 2.5, rtol=1e-13)

    # Length-1 1-D array sigma2 matches scalar sigma2; masked scalar emits no warning.
    m_arr_sig = susie_rs.compute_marginal_bhat_shat(
        xc, y_mat, predictor_weights=pw, sigma2=np.array([0.5])
    )
    assert same_bits(m_arr_sig.Shat, m_sig.Shat)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_masked_sig = susie_rs.compute_marginal_bhat_shat(
            xc, y_mat, predictor_weights=pw, sigma2=np.ma.masked_array(0.5, mask=True)
        )
    assert np.all(np.isnan(m_masked_sig.Shat))
    with pytest.raises(AttributeError):
        m_sig.Bhat = np.zeros((p, 2))  # type: ignore[misc]


@needs_fits
def test_compute_suff_stat_feeds_susie_ss_and_matches_susie(locus):
    n, p = locus.X.shape
    ss = susie_rs.compute_suff_stat(locus.X, locus.y)
    assert ss.XtX.shape == (p, p) and ss.XtX.flags.f_contiguous and not ss.XtX.flags.writeable
    assert ss.Xty.shape == (p,) and ss.X_colmeans.shape == (p,)
    assert ss.n == n and isinstance(ss.n, int)

    fit_ind = susie_rs.susie(locus.X, locus.y, L=5, seed=1)
    fit_ss = susie_rs.susie_ss(
        ss.XtX,
        ss.Xty,
        ss.yty,
        ss.n,
        X_colmeans=ss.X_colmeans,
        y_mean=ss.y_mean,
        L=5,
        seed=1,
    )
    assert np.allclose(fit_ind.pip, fit_ss.pip, atol=1e-10)

    # standardize=True scales XtX and Xty by column SDs.
    ss_std = susie_rs.compute_suff_stat(locus.X, locus.y, standardize=True)
    assert np.allclose(np.diag(ss_std.XtX), n - 1, rtol=1e-12)

    # A 2-D column y stops with R's "non-conformable arguments", matching small-suff-stat.
    with pytest.raises(ValueError, match="non-conformable arguments") as err:
        susie_rs.compute_suff_stat(locus.X, locus.y.reshape(-1, 1))
    assert err.value.r_stop is True

    # Identical across C-ordered X; dataclass is frozen.
    ss_c = susie_rs.compute_suff_stat(np.ascontiguousarray(locus.X), locus.y)
    with pytest.raises(AttributeError):
        ss.n = 0  # type: ignore[misc]
    assert same_bits(ss.XtX, ss_c.XtX)
    assert same_bits(ss.Xty, ss_c.Xty)
    assert_same_fit(
        fit_ss,
        susie_rs.susie_ss(
            ss_c.XtX,
            ss_c.Xty,
            ss_c.yty,
            ss_c.n,
            X_colmeans=ss_c.X_colmeans,
            y_mean=ss_c.y_mean,
            L=5,
            seed=1,
        ),
    )


@needs_fits
def test_univariate_helpers_validate_arguments(locus):
    with pytest.raises(ValueError, match="should be one of “lmfit”, “sumstats”") as err:
        susie_rs.univariate_regression(locus.X, locus.y, method="bogus")
    assert err.value.r_stop is True
    with pytest.raises(TypeError, match="center must be True or False"):
        susie_rs.univariate_regression(locus.X, locus.y, center="yes")
    with pytest.raises(TypeError, match="standardize must be True or False"):
        susie_rs.compute_suff_stat(locus.X, locus.y, standardize=1)
    with pytest.raises(ValueError, match="y has length 3"):
        susie_rs.univariate_regression(locus.X, np.zeros(3))
    with pytest.raises(ValueError, match="predictor_weights has length 2"):
        susie_rs.compute_marginal_bhat_shat(locus.X, locus.y, predictor_weights=[1.0, 2.0])
    with pytest.raises(TypeError, match="sigma2 must be a real number or None"):
        susie_rs.compute_marginal_bhat_shat(locus.X, locus.y, sigma2="0.5")
    with pytest.raises(ValueError, match="sigma2 must be a scalar"):
        susie_rs.compute_marginal_bhat_shat(locus.X, locus.y, sigma2=[0.5, 1.0])
    with pytest.raises(ValueError, match="y has length 3"):
        susie_rs.calc_z(locus.X, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="non-conformable arguments") as err:
        susie_rs.compute_marginal_bhat_shat(locus.X, np.zeros((3, 2)))
    assert err.value.r_stop is True
    with pytest.raises(NotImplementedError):
        susie_rs.univariate_regression(locus.X, np.column_stack([locus.y, locus.y]))
    with pytest.raises(NotImplementedError):
        susie_rs.univariate_regression(locus.X, np.full_like(locus.y, np.nan))


@needs_fits
def test_parity_guards_named_univariate_inputs(tmp_path, locus):
    p = locus.X.shape[1]
    w = parity._Writer(tmp_path)
    named_x = susie_rs.Named(locus.X, colnames=[f"v{j}" for j in range(p)])
    for fn, args in [
        ("compute_suff_stat", {"X": named_x, "y": locus.y}),
        ("compute_marginal_bhat_shat", {"X": named_x, "Y": locus.y}),
        (
            "univariate_regression",
            {"X": locus.X, "y": susie_rs.Named(locus.y, names=[f"r{i}" for i in range(locus.n)])},
        ),
    ]:
        with pytest.raises(parity.NotExposed):
            parity._plain_node(w, fn, args)


def test_is_symmetric_matrix_matches_rfast_and_logical_matrices():
    sr = susie_rs.is_symmetric_matrix
    assert sr(np.array([[np.nan, -0.0], [0.0, 1.0]]))
    assert not sr([[1.0, np.nan], [np.nan, 1.0]])
    assert not sr([[1.0, 1.0], [1.0 + 1e-12, 1.0]])
    assert sr([[1, 7], [7, 2], [9, 0]])
    assert not sr(np.zeros((3, 2), dtype=bool))
    assert sr([["a", "b"], ["b", "c"]])
    with pytest.raises(NotImplementedError, match="read beyond"):
        sr(np.zeros((1, 3)))


@needs_fits
@needs_linux_fixtures
@pytest.mark.parametrize("slice_name", ["univariate", "univariate-extra"])
def test_univariate_fixtures_match_the_oracle_bit_for_bit(slice_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        summary = parity.run_slice(FIXTURES / slice_name)
    assert not summary["failed"], summary
    assert not summary["refused"], summary
    assert summary["matched"] + len(summary["not_exposed"]) == summary["cases"]
    assert not summary["not_exposed"]


@needs_fits
@needs_linux_fixtures
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("univariate/sim-uni", "betahat"),
        ("univariate/sim-uni-residuals", "residuals"),
        ("univariate/sim-calc-z-matrix", "value"),
        ("univariate/sim-marginal", "Bhat"),
        ("univariate/sim-suff-stat-std", "XtX"),
    ],
)
def test_univariate_flipped_bit_fails_parity(case, field):
    report = flipped(FIXTURES / case, field)
    assert not report["passed"]
    expected = "output" if field == "value" else f"output/{field}"
    assert lands_in(report, expected), report
