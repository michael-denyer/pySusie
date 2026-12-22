"""Low-level IBSS entry points and user-supplied fit callbacks."""

import platform
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import REPO, assert_same_fit, needs_armadillo, needs_fits

import pysusie as sr
import susie_parity as parity
from pysusie import _fit

PRIOR_HOOKS = REPO / "oracle" / "probes" / "results" / "prior-hooks.txt"
# R's NA_integer_.
NA_INTEGER = int(np.iinfo(np.int32).min)


def oracle_values(label):
    """One line of oracle/probes/results/prior-hooks.txt, from this host's oracle run."""
    host = {("Darwin", "arm64"): "aarch64-apple-darwin", ("Linux", "x86_64"): "x86_64-pc-linux"}[
        (platform.system(), platform.machine())
    ]
    ours = False
    for line in PRIOR_HOOKS.read_text().splitlines():
        name, *values = line.split()
        if values[:1] == ["susieR"]:
            ours = name.startswith(host)
        elif ours and name == label:
            return [float.fromhex(value) for value in values]
    raise KeyError(label)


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
    # oracle/probes/prior-hooks.R registers both hooks as S3 methods of the data's class.
    for name in ("alpha", "mu", "mu2", "KL", "elbo", "V"):
        actual = getattr(result, name).ravel(order="F")
        np.testing.assert_array_equal(actual, oracle_values(f"fixed-{name}"), err_msg=name)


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
    # oracle/probes/prior-hooks.R, whose R hook also rebases fitted_without_l on effect 1.
    np.testing.assert_array_equal(actual, oracle_values(f"rebase-{phase}"))


@needs_fits
def test_standalone_replace_recomputes_only_changed_posterior(ibss_case):
    x, y, options = ibss_case
    prepared = sr.susie(x, y, init_only=True, intercept=False, standardize=False, **options)
    model = sr.ibss_initialize(prepared.data, prepared.params)
    mu = model.mu.copy()
    mu[0, 0] = 2
    changed = model.replace(mu=mu, mu2=mu**2)
    # The expected squared residual falls from |y|^2 = 24 to |y - x0|^2 + |x0|^2 = 16, so with
    # sigma2 = 2 the objective rises by 2, also after a replace that keeps alpha and mu.
    objectives = [
        sr.get_objective(prepared.data, prepared.params, m)
        for m in (model, changed.replace(V=model.V))
    ]
    assert objectives[1] - objectives[0] == pytest.approx(2.0)
    stale = model.replace(mu=mu)
    with ThreadPoolExecutor(8) as pool:
        reads = list(pool.map(lambda _: stale.fitted, range(32)))
    np.testing.assert_array_equal(reads, np.tile(x[:, 0], (32, 1)))
    np.testing.assert_array_equal(model.fitted, np.zeros(len(y)))
    np.testing.assert_array_equal(changed.fitted, x[:, 0])
    np.testing.assert_array_equal(changed.replace(V=model.V).fitted, x[:, 0])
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
    assert copied.trace["alpha"] == unchanged.trace["alpha"]

    other = sr.susie(x, y, init_only=True, **options)
    foreign = sr.ibss_initialize(other.data, other.params)
    with pytest.raises(ValueError, match="model from another fit"):
        run(lambda *args: sr.PriorHookResult(1, foreign))


def _rank_warnings(caught):
    return sum("rank-deficient" in str(w.message) for w in caught)


@needs_fits
@pytest.mark.parametrize("shape", [(5, 10), (20, 5)])
@pytest.mark.parametrize("kind", ["individual", "ss", "rss"])
def test_inf_phases_use_the_decomposition_of_their_preparation(kind, shape):
    """With 5 rows and 10 centred columns, XtX is rank-deficient. In a probe on the macOS oracle,
    susieR 4134b03 warns about it once in the init_only constructor (for susie_ss, an option
    only Python has, that is sufficient_stats_constructor) and once in a full fit, and never in
    ibss_initialize, get_objective, ibss_finalize or susie_workhorse on the prepared data.
    Individual data and a full-rank XtX warn nowhere."""
    n, p = shape
    x = np.array([[(i + 1) * (j + 2) % 7 + 0.3 * i * j for j in range(p)] for i in range(n)])
    x -= x.mean(axis=0)
    y = np.array([(i * 5 + 3) % 9 * 0.4 - 1.1 for i in range(n)])
    y -= y.mean()
    xtx = np.asfortranarray(x.T @ x)
    xty = x.T @ y
    yty = float(y @ y)
    z = xty / np.sqrt(np.diag(xtx) * yty / (n - 1))
    constructors = {
        "individual": (sr.susie, (x, y)),
        "ss": (sr.susie_ss, (xtx, xty, yty, n)),
        "rss": (sr.susie_rss, (z, np.corrcoef(x, rowvar=False), n)),
    }
    constructor, args = constructors[kind]
    options = {"L": 2, "unmappable_effects": "inf"}
    warns = int(n + 1 < p and kind != "individual")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepared = constructor(*args, init_only=True, **options)
    assert _rank_warnings(caught) == warns

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sr.ibss_initialize(prepared.data, prepared.params)
        objective = sr.get_objective(prepared.data, prepared.params, model)
        again = sr.get_objective(prepared.data, prepared.params, model)
        fit = sr.ibss_finalize(prepared.data, prepared.params, model)
        workhorse = sr.susie_workhorse(prepared.data, prepared.params)
    assert _rank_warnings(caught) == 0
    assert np.isfinite(objective)
    assert again == objective
    np.testing.assert_array_equal(fit.alpha, model.alpha)
    assert fit.tau2 == 0
    assert (fit.omega_var is None) == (kind != "individual")
    assert (fit.XtOmegay is None) == (kind != "individual")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        expected = constructor(*args, **options)
    assert _rank_warnings(caught) == warns
    assert_same_fit(workhorse, expected)


@needs_armadillo
@pytest.mark.parametrize("unmappable", ["ash", "ash_filter_archived"])
@pytest.mark.parametrize("kind", ["individual", "ss", "rss"])
def test_ash_phases_of_a_preparation_match_the_full_fit(kind, unmappable):
    """The phases of a prepared ash fit, which read the setup that init_only built, give the
    full fit. Before any update has fitted theta, ibss_finalize returns what the macOS oracle
    (susieR 4134b03) returns: no ash_pi, tau2 0 and theta all zeros. The Rust tests in
    fit::phases show that the phases build no setup of their own."""
    n, p = 20, 5
    x = np.array([[(i + 1) * (j + 2) % 7 + 0.3 * i * j for j in range(p)] for i in range(n)])
    x -= x.mean(axis=0)
    y = np.array([(i * 5 + 3) % 9 * 0.4 - 1.1 for i in range(n)])
    y -= y.mean()
    xtx = np.asfortranarray(x.T @ x)
    xty = x.T @ y
    yty = float(y @ y)
    z = xty / np.sqrt(np.diag(xtx) * yty / (n - 1))
    constructors = {
        "individual": (sr.susie, (x, y)),
        "ss": (sr.susie_ss, (xtx, xty, yty, n)),
        "rss": (sr.susie_rss, (z, np.corrcoef(x, rowvar=False), n)),
    }
    constructor, args = constructors[kind]
    options = {"L": 2, "unmappable_effects": unmappable}
    prepared = constructor(*args, init_only=True, **options)
    model = sr.ibss_initialize(prepared.data, prepared.params)
    objective = sr.get_objective(prepared.data, prepared.params, model)
    assert np.isfinite(objective)
    assert sr.get_objective(prepared.data, prepared.params, model) == objective
    fit = sr.ibss_finalize(prepared.data, prepared.params, model)
    assert fit.ash_pi is None
    assert fit.tau2 == 0
    np.testing.assert_array_equal(fit.theta, np.zeros(p))
    np.testing.assert_array_equal(fit.alpha, model.alpha)
    workhorse = sr.susie_workhorse(prepared.data, prepared.params)
    assert_same_fit(workhorse, constructor(*args, **options))


def _finalize_inputs(kind):
    n, p = 20, 5
    x = np.array([[(i + 1) * (j + 2) % 7 + 0.3 * i * j for j in range(p)] for i in range(n)])
    x -= x.mean(axis=0)
    y = np.array([(i * 5 + 3) % 9 * 0.4 - 1.1 for i in range(n)])
    y -= y.mean()
    xtx = np.asfortranarray(x.T @ x)
    xty = x.T @ y
    yty = float(y @ y)
    z = xty / np.sqrt(np.diag(xtx) * yty / (n - 1))
    constructors = {
        "individual": (sr.susie, (x, y)),
        "ss": (sr.susie_ss, (xtx, xty, yty, n)),
        "rss": (sr.susie_rss, (z, np.corrcoef(x, rowvar=False), n)),
    }
    return constructors[kind]


def _concentrated_model(prepared):
    """The initialized model with its first effect on the first variable, so a snapshot of it
    keeps alpha rows."""
    model = sr.ibss_initialize(prepared.data, prepared.params)
    alpha = np.array(model.alpha)
    alpha[0] = [0.9, 0.025, 0.025, 0.025, 0.025]
    return model.replace(alpha=alpha)


@needs_fits
@pytest.mark.parametrize("track_fit", [False, True])
@pytest.mark.parametrize("iter", [None, 0, 3])
@pytest.mark.parametrize("kind", ["individual", "ss", "rss"])
def test_ibss_finalize_reports_the_iteration_count_it_is_given(kind, iter, track_fit):
    """Keep the iteration count ibss_finalize is given, 0 included.

    Without one, niter and the iteration of the snapshot it adds are None, as the macOS oracle
    (susieR 4134b03) gives NA_integer_, and the fit has no elbo.
    """
    constructor, args = _finalize_inputs(kind)
    prepared = constructor(*args, L=2, track_fit=track_fit, init_only=True)
    model = _concentrated_model(prepared)
    fit = sr.ibss_finalize(prepared.data, prepared.params, model, iter=iter)
    assert fit.niter == iter
    assert sr.susie_get_niter(fit) == iter
    assert fit.elbo is None
    assert sr.susie_get_objective(fit) is None
    assert sr.susie_get_objective(fit, last_only=False) is None
    if not track_fit:
        assert fit.trace is None
        return
    assert fit.trace["meta"]["niter"] == iter
    assert fit.trace["alpha"]["iteration"]
    for section in ("alpha", "effect", "iteration"):
        iterations = fit.trace[section]["iteration"]
        assert iterations == [iter] * len(iterations), section
    assert len(fit.trace["iteration"]["iteration"]) == 1

    again = sr.ibss_finalize(prepared.data, prepared.params, model, tracking=fit.trace)
    assert again.niter is None
    assert again.trace["meta"]["niter"] is None
    assert again.trace["iteration"]["iteration"] == [iter, None]


@needs_fits
def test_the_parity_writer_lays_out_an_absent_iteration_count(tmp_path):
    """Write R's NA for the count and the snapshot's iteration of ibss_finalize without iter."""
    constructor, args = _finalize_inputs("individual")
    prepared = constructor(*args, L=2, track_fit=True, init_only=True)
    model = _concentrated_model(prepared)
    with _fit._raw() as raw:
        fit = sr.ibss_finalize(prepared.data, prepared.params, model)
    node = parity._fit_node(parity._Writer(tmp_path), fit, raw)

    def item(parent, name):
        return parent["items"][parent["names"].index(name)]

    def ints(leaf):
        return np.fromfile(tmp_path / leaf["file"], dtype=np.int32).tolist()

    trace = item(node, "trace")
    assert "elbo" not in node["names"]
    assert ints(item(node, "niter")) == [NA_INTEGER]
    assert ints(item(item(trace, "meta"), "niter")) == [NA_INTEGER]
    assert ints(item(item(trace, "alpha"), "iteration")) == [NA_INTEGER]
    assert ints(item(item(trace, "effect"), "iteration")) == [NA_INTEGER] * 2
    assert ints(item(item(trace, "iteration"), "iteration")) == [NA_INTEGER]
