"""Low-level IBSS entry points and user-supplied fit callbacks."""

import platform

import numpy as np
import pytest
from conftest import needs_fits

import pysusie as sr


@pytest.fixture
def ibss_case():
    x = np.array([[1, -1, 0, 2, -2, 1], [0, 1, 1, -1, 0, -1]], dtype=float).T
    y = np.array([2, -1, 1, 3, -3, 0], dtype=float)
    options = {
        "L": 2,
        "residual_variance": 2.0,
        "estimate_residual_variance": False,
        "estimate_prior_method": "EM",
        "max_iter": 2,
        "coverage": 0.0,
    }
    return x, y, options


def assert_same_fit(actual, expected):
    for name in ("V", "alpha", "mu", "mu2", "KL", "elbo", "pip"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert actual.niter == expected.niter
    assert actual.converged == expected.converged


@needs_fits
def test_initialize_objective_finalize_match_locked_susier(ibss_case):
    x, y, options = ibss_case
    prepared = sr.susie(x, y, init_only=True, track_fit=True, **options)
    # Preparation owns data even when the inputs were borrowed by the constructor.
    x.fill(np.nan)
    y.fill(np.nan)
    assert prepared.data.kind == "individual"
    assert prepared.params.L == 2

    model = sr.ibss_initialize(prepared.data, prepared.params)
    np.testing.assert_array_equal(model.alpha, np.full((2, 2), 0.5))
    np.testing.assert_array_equal(model.KL, np.full(2, np.nan))
    assert model.sigma2 == 2
    assert not model.alpha.flags.writeable
    expected = -13.426406074241205
    assert sr.get_objective(prepared.data, prepared.params, model) == pytest.approx(expected)
    fit = sr.ibss_finalize(prepared.data, prepared.params, model, elbo=[-1])
    assert fit.elbo is None
    assert sr.susie_get_niter(fit) is None
    assert not fit.converged
    np.testing.assert_array_equal(fit.alpha, model.alpha)
    np.testing.assert_array_equal(fit.pip, [0.75, 0.75])
    np.testing.assert_allclose(fit.fitted, np.full(6, 1 / 3))
    assert fit.trace["iteration"]["iteration"] == [None]
    assert fit.trace["meta"]["niter"] is None

    updated = sr.ibss_finalize(prepared.data, prepared.params, model, iter=4, tracking=fit.trace)
    assert updated.niter == 4
    assert updated.trace["iteration"]["iteration"] == [None, 4]
    assert updated.trace["meta"]["niter"] == 4


@needs_fits
@pytest.mark.filterwarnings("ignore:.*IBSS algorithm did not converge")
@pytest.mark.parametrize("kind", ["individual", "ss", "rss", "rss_lambda", "trendfilter"])
def test_workhorse_matches_constructor(ibss_case, kind):
    x, y, options = ibss_case
    sufficient = sr.compute_suff_stat(x, y)
    r = np.corrcoef(x, rowvar=False)
    z = np.array([3.0, -1.0])
    constructors = {
        "individual": (sr.susie, (x, y), {}),
        "ss": (sr.susie_ss, (sufficient.XtX, sufficient.Xty, sufficient.yty, len(y)), {}),
        "rss": (sr.susie_rss, (z, r, len(y)), {}),
        "rss_lambda": (sr.susie_rss_lambda, (z, r, len(y)), {"lambda_": 0.1}),
        "trendfilter": (sr.susie_trendfilter, (y,), {"use_mad": False}),
    }
    constructor, args, extras = constructors[kind]
    prepared = constructor(*args, init_only=True, **options, **extras)
    assert prepared.data.kind == kind
    model = sr.ibss_initialize(prepared.data, prepared.params)
    assert model.alpha.shape == (2, len(y) if kind == "trendfilter" else 2)
    assert np.isfinite(sr.get_objective(prepared.data, prepared.params, model))
    expected = constructor(*args, **options, **extras)
    assert_same_fit(sr.susie_workhorse(prepared.data, prepared.params), expected)


@needs_fits
def test_ibss_phases_reject_mismatched_inputs(ibss_case):
    x, y, options = ibss_case
    a = sr.susie(x, y, init_only=True, **options)
    b = sr.susie(x, y, init_only=True, **options)
    model = sr.ibss_initialize(a.data, a.params)
    with pytest.raises(ValueError, match="same SuSiE constructor"):
        sr.ibss_initialize(a.data, b.params)
    with pytest.raises(ValueError, match="does not belong"):
        sr.get_objective(b.data, b.params, model)
    with pytest.raises(ValueError, match="original shape"):
        model.replace(alpha=np.ones((3, 2)))
    with pytest.raises(ValueError, match="equal lengths"):
        sr.SerStatistics([1, 2], [1])
    with pytest.raises(ValueError, match="out of range"):
        sr.pre_loglik_prior_hook(a.data, a.params, model, sr.SerStatistics([1, 2], [1, 1]), 2, 1)


@needs_fits
@pytest.mark.filterwarnings("ignore:.*IBSS algorithm did not converge")
def test_live_prior_hooks_match_pinned_r_registration(ibss_case):
    x, y, options = ibss_case
    prepared = sr.susie(x, y, init_only=True, **options)
    seen = []

    def pre(data, params, model, stats, l, v):
        assert data is prepared.data and params is prepared.params
        assert stats.betahat.shape == stats.shat2.shape == (2,)
        assert not stats.betahat.flags.writeable
        seen.append(("pre", l, v))
        return sr.PriorHookResult(0.5, model)

    def post(data, params, model, stats, l, v):
        assert np.isfinite(model.KL[l])
        seen.append(("post", l, v))
        return sr.PriorHookResult(1.5, model)

    result = sr.susie_workhorse(prepared.data, prepared.params, hooks=sr.PriorHooks(pre, post))
    initial_v = sr.ibss_initialize(prepared.data, prepared.params).V
    assert seen == [
        ("pre", 0, initial_v[0]),
        ("post", 0, 0.5),
        ("pre", 1, initial_v[1]),
        ("post", 1, 0.5),
        ("pre", 0, 1.5),
        ("post", 0, 0.5),
        ("pre", 1, 1.5),
        ("post", 1, 0.5),
    ]
    # susieR 4134b03, R 4.5.2 and reference BLAS on macOS arm64, with both individual
    # S3 methods registered. Each host uses its own R-compatible elementary functions.
    expected = {
        "alpha": [
            "0x1.b2f439b358e24p-1",
            "0x1.737b34fee61aap-1",
            "0x1.342f19329c772p-3",
            "0x1.1909960233cadp-2",
        ],
        "mu": [
            "0x1.d365627c65596p-1",
            "0x1.53ab1749e1a4bp-1",
            "-0x1.033e6ca2f4955p-2",
            "-0x1.6f7a054068318p-4",
        ],
        "mu2": [
            "0x1.0e3a519711022p+0",
            "0x1.531e6574ac527p-1",
            "0x1.253010a630348p-2",
            "0x1.d7986a70d9d3bp-3",
        ],
        "KL": ["0x1.1d69620a09268p+0", "0x1.1c0660fe9baap-1"],
        "elbo": ["-0x1.771f3cc4c78a9p+3", "-0x1.726f431a6056fp+3"],
    }
    for name, reference in expected.items():
        actual = getattr(result, name).ravel(order="F")
        values = [float.fromhex(value) for value in reference]
        if platform.system() == "Darwin":
            np.testing.assert_array_equal(actual, values, err_msg=name)
        else:
            np.testing.assert_allclose(actual, values, rtol=1e-13, err_msg=name)
    np.testing.assert_array_equal(result.V, [1.5, 1.5])


@needs_fits
@pytest.mark.filterwarnings("ignore:.*IBSS algorithm did not converge")
@pytest.mark.parametrize("method", ["optim", "EM", "simple"])
def test_default_prior_hooks_match_ordinary_fit(ibss_case, method):
    x, y, options = ibss_case
    prepared = sr.susie(x, y, init_only=True, **{**options, "estimate_prior_method": method})
    expected = sr.susie_workhorse(prepared.data, prepared.params)
    model = sr.ibss_initialize(prepared.data, prepared.params)
    stats = sr.SerStatistics([0, 0], [1, 1])
    if method != "EM":
        update = sr.pre_loglik_prior_hook(prepared.data, prepared.params, model, stats, 0, 1.0)
        assert update.V == 0.0 and update.model is model
    else:
        replacement = model.replace(mu2=np.array([[2.0, 4.0], [1.0, 1.0]]))
        update = sr.post_loglik_prior_hook(
            prepared.data, prepared.params, replacement, stats, 0, 1.0
        )
        assert update.V == 3.0 and update.model is replacement
    hooks = sr.PriorHooks(sr.pre_loglik_prior_hook, sr.post_loglik_prior_hook)
    actual = sr.susie_workhorse(prepared.data, prepared.params, hooks=hooks)
    assert_same_fit(actual, expected)


@needs_fits
@pytest.mark.filterwarnings("ignore:.*IBSS algorithm did not converge")
def test_prior_hook_model_replacement_and_callback_error(ibss_case):
    x, y, options = ibss_case
    prepared = sr.susie(x, y, init_only=True, **options)

    def post(data, params, model, stats, l, v):
        changed = model.KL.copy()
        changed[l] = 0.125
        return sr.PriorHookResult(v, model.replace(KL=changed))

    result = sr.susie_workhorse(prepared.data, prepared.params, hooks=sr.PriorHooks(post=post))
    np.testing.assert_array_equal(result.KL, [0.125, 0.125])

    def fail(*args):
        raise LookupError("from my hook")

    with pytest.raises(LookupError, match="from my hook"):
        sr.susie_workhorse(prepared.data, prepared.params, hooks=sr.PriorHooks(pre=fail))

    mixture = sr.susie(x, y, init_only=True, prior_variance_grid=[0.1, 0.5], **options)
    fit = sr.susie_workhorse(mixture.data, mixture.params, hooks=sr.PriorHooks(fail, fail))
    assert fit.lbf_grid is not None
    model = sr.ibss_initialize(mixture.data, mixture.params)
    assert sr.ibss_finalize(mixture.data, mixture.params, model).lbf_grid is None


def test_block_ascent_forwards_data_and_handles_explicit_convergence():
    seen = []

    def step(model, data, iteration):
        seen.append((data, iteration))
        return {
            "model": {"elbo": model["elbo"] + data},
            "data": data + 1,
            "converged": np.bool_(iteration == 2),
        }

    result = sr.block_coordinate_ascent({"elbo": np.array([5.0])}, 2, step)
    assert seen == [(2, 1), (3, 2)]
    assert result["converged"] is True
    np.testing.assert_array_equal(result["elbo"], [10])


def test_block_ascent_rolls_back_mutation_and_reports_decrease(caplog):
    initial = {"elbo": np.array([5.0])}

    def reject(candidate, data, iteration):
        candidate["elbo"][0] -= 2
        return {"model": candidate}

    with caplog.at_level("INFO", logger="pysusie"):
        result = sr.block_coordinate_ascent(initial, None, reject, verbose=True)
    np.testing.assert_array_equal(result["elbo"], [5])
    np.testing.assert_array_equal(initial["elbo"], [5])
    assert result["converged"] is True
    assert "rejecting update and stopping" in caplog.text


def test_block_ascent_relative_tolerance_and_exhaustion():
    def step(model, data, iteration):
        return {"model": {"elbo": model["elbo"] + data}}

    assert sr.block_coordinate_ascent({"elbo": np.array([1000.0])}, 0.5, step)["converged"]
    with pytest.warns(sr.SusieWarning, match="did not converge in 2"):
        result = sr.block_coordinate_ascent({"elbo": np.array([1.0])}, 2, step, max_iter=2)
    assert result["converged"] is False


@needs_fits
@pytest.mark.filterwarnings("ignore:.*IBSS algorithm did not converge")
@pytest.mark.parametrize("phase", ["pre", "post"])
def test_hook_replacing_another_effect_rebases_fitted(ibss_case, phase):
    x, y, options = ibss_case
    options.update(estimate_prior_variance=False, max_iter=1, intercept=False, standardize=False)
    prepared = sr.susie(x, y, init_only=True, **options)

    def negate_first(data, params, model, stats, effect, v):
        if effect != 1:
            return None
        mu = model.mu.copy()
        mu[0] *= -1
        return sr.PriorHookResult(v, model.replace(mu=mu))

    fit = sr.susie_workhorse(
        prepared.data, prepared.params, hooks=sr.PriorHooks(**{phase: negate_first}), seed=7
    )
    actual = fit.fitted.ravel()
    np.testing.assert_allclose(actual, sr.predict(fit, newx=x).ravel(), atol=1e-15)
    # susieR 4134b03 on macOS arm64. The registered callback also sets fitted_without_l
    # to compute_Xb(data$X, model$alpha[1,] * model$mu[1,]) after negating the first row.
    reference = [
        "-0x1.0578f755723b1p+0",
        "0x1.2d216db4b7b65p+0",
        "0x1.3d43b2fa2bda4p-3",
        "-0x1.194d328514f8bp+1",
        "0x1.0578f755723b1p+1",
        "-0x1.2d216db4b7b65p+0",
    ]
    expected = [float.fromhex(value) for value in reference]
    if platform.system() == "Darwin":
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-13)


@needs_fits
def test_standalone_replace_recomputes_only_changed_posterior(ibss_case):
    x, y, options = ibss_case
    prepared = sr.susie(x, y, init_only=True, intercept=False, standardize=False, **options)
    model = sr.ibss_initialize(prepared.data, prepared.params)
    mu = model.mu.copy()
    mu[0, 0] = 2
    changed = model.replace(mu=mu, mu2=mu**2)
    np.testing.assert_array_equal(model.fitted, np.zeros(len(y)))
    np.testing.assert_array_equal(changed.fitted, x[:, 0])
    alpha = changed.alpha.copy()
    alpha[0] = [1, 0]
    changed = changed.replace(alpha=alpha)
    fit = sr.ibss_finalize(prepared.data, prepared.params, changed, seed=7)
    np.testing.assert_array_equal(fit.fitted.ravel(), 2 * x[:, 0])
    np.testing.assert_array_equal(fit.fitted.ravel(), sr.predict(fit, newx=x).ravel())


@needs_fits
@pytest.mark.filterwarnings("ignore:.*IBSS algorithm did not converge")
@pytest.mark.parametrize("kind", ["individual", "ss", "slot"])
def test_hook_edits_reach_the_next_sweep(ibss_case, kind):
    x, y, options = ibss_case
    options.update(standardize=False, estimate_prior_variance=False, init_only=True)
    if kind == "ss":
        prepared = sr.susie_ss(x.T @ x, x.T @ y, y @ y, len(y), **options)
    else:
        if kind == "slot":
            options["slot_prior"] = sr.slot_prior_betabinom(c_hat_init=[0.5, 0.25])
        prepared = sr.susie(x, y, intercept=False, **options)
    seen = []

    def pre(data, params, model, stats, effect, v):
        if effect == 0:
            seen.append((model, stats.betahat.copy()))

    def post(data, params, model, stats, effect, v):
        if effect != 1:
            return None
        mu = model.mu.copy()
        mu[0] *= -1
        return sr.PriorHookResult(v, model.replace(mu=mu, pi=[0.75, 0.25]))

    fit = sr.susie_workhorse(
        prepared.data, prepared.params, hooks=sr.PriorHooks(pre=pre, post=post), seed=7
    )
    assert len(seen) == 2
    model, betahat = seen[1]
    np.testing.assert_array_equal(model.pi, [0.75, 0.25])
    # Replacing only the other row must leave effect 0's regression on effect 1's residual.
    mu = model.mu.copy()
    mu[0] = 0
    without = model.replace(mu=mu).fitted
    xty = x.T @ y - without if kind == "ss" else x.T @ (y - without)
    np.testing.assert_allclose(betahat, xty / np.diag(x.T @ x), rtol=2e-15)
    if kind != "ss":
        np.testing.assert_allclose(fit.fitted, sr.predict(fit, newx=x).ravel(), atol=1e-15)


@needs_fits
@pytest.mark.filterwarnings("ignore:.*IBSS algorithm did not converge")
def test_noop_model_copy_preserves_bits_and_foreign_hook_is_rejected(ibss_case):
    x, y, options = ibss_case
    prepared = sr.susie(x, y, init_only=True, track_fit=True, **options)

    def same(data, params, model, stats, effect, v):
        return sr.PriorHookResult(v, model.replace(alpha=model.alpha, mu=model.mu, pi=model.pi))

    def run(post):
        return sr.susie_workhorse(
            prepared.data, prepared.params, hooks=sr.PriorHooks(post=post), seed=7
        )

    unchanged = run(lambda data, params, model, stats, effect, v: sr.PriorHookResult(v, model))
    copied = run(same)
    assert_same_fit(copied, unchanged)
    assert copied.fitted.tobytes() == unchanged.fitted.tobytes()
    assert copied.trace["alpha"] == unchanged.trace["alpha"]

    other = sr.susie(x, y, init_only=True, **options)
    foreign = sr.ibss_initialize(other.data, other.params)
    with pytest.raises(ValueError, match="model from another fit"):
        run(lambda *args: sr.PriorHookResult(1, foreign))
