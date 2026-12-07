"""Fit and diagnostic edge cases exercised against the pinned R 4.5.2 oracle."""

import numpy as np
import pytest
from conftest import assert_same_fit, needs_fits

import susie_rs as sr
from susie_rs._warnings import record

pytestmark = needs_fits
X = np.array([[1, 3], [2, 0], [4, -3], [5, 0.4], [2, 0.5], [3, 1]])
Y = X[:, 0] + np.array([0.2, 0.2, 0, -0.3, 0.1, 0.4])
Z = [6.0, 0.5, 3.0]
R = np.eye(3)


@pytest.mark.parametrize("median", [None, 0.5])
def test_only_summary_statistics_use_the_median_cutoff_alone(median):
    options = {"min_abs_corr": None, "median_abs_corr": median, "seed": 3}
    individual = sr.susie(X, Y, **options)
    assert individual.sets is None
    assert_same_fit(individual, sr.susie(X, Y, refine=True, **options))
    assert sr.get_cs_correlation(individual, X=X) is None
    assert sr.susie_rss_lambda(Z, R, 100, lambda_=0.1, **options).sets is None

    rss = sr.susie_rss(Z, R, 100, R_mismatch="eb", **options)
    assert (rss.sets is None) == (median is None)
    diag = rss.R_finite_diagnostics
    assert (diag["ser_model"]["sets"] is None) == (median is None)
    if median is None:
        assert diag["R_sensitivity_flag"] is False
        warm = sr.susie_rss(Z, R, 100, R_mismatch="eb", model_init=rss, **options)
        assert warm.R_finite_diagnostics["ser_model"]["sets"] is None
        assert np.array_equal(sr.susie_get_pip(rss), rss.pip)


def test_mismatch_ser_purity_is_evaluated_before_ibss():
    with record() as messages, pytest.warns(sr.SusieWarning, match="did not converge"):
        sr.susie_rss(Z, R, 100, R_mismatch="eb", median_abs_corr=0.5, max_iter=1, L=1)
    assert [text.startswith("HINT: Both") for _, text in messages] == [
        False,
        True,
        False,
        False,
        True,
    ]
    assert messages[2][1].startswith("WARNING: IBSS")


def test_auto_preserves_matrix_type_and_missing_loop_condition():
    with pytest.raises(ValueError, match="Input X must be a double-precision matrix"):
        sr.susie_auto(X.astype(bool), Y)
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        sr.susie_auto(X, Y, L_max=np.nan)


@pytest.mark.timeout(10)
@pytest.mark.parametrize("effects", [0.5, np.inf])
def test_greedy_refuses_rounds_that_cannot_grow(effects):
    start = sr.susie_init_coef([0], [0.5], 3)
    with pytest.raises(NotImplementedError, match="no further increase"):
        sr.susie_rss(Z, R, 100, model_init=start, L=effects, L_greedy=1, greedy_lbf_cutoff=-100)


def test_prior_check_propagates_a_missing_em_variance():
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        sr.susie_ss(
            99 * R,
            Z,
            99,
            100,
            check_prior=True,
            estimate_prior_method="EM",
            scaled_prior_variance=np.inf,
        )


def test_empty_cached_spectrum_keeps_each_estimators_result():
    empty = np.empty((0, 0))
    ld = sr.LD(empty, eigen=sr.Eigen(np.empty(0), empty))
    assert sr.estimate_s_rss([], ld, 100) == 0.999999971402726
    assert sr.estimate_s_rss([], ld, 100, method="null-partialmle") == 0.0
    with pytest.raises(ValueError, match="subscript out of bounds"):
        sr.estimate_s_rss([], ld, 100, method="null-pseudomle")
    with pytest.raises(ValueError, match="subscript out of bounds"):
        sr.kriging_rss([], ld, 100, s=0)
    with pytest.raises(ValueError, match="n must be greater than 1"):
        sr.kriging_rss([], ld, 1, s=0)
