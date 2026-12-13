"""Public API signatures, defaults, control fields, and basic fit conventions."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    assert_same_fit,
    needs_fits,
    needs_linux_fixtures,
    needs_parity_harness,
)

import pysusie
import susie_parity as parity
from pysusie import _core, _fit

# susieR 2.0.0's formals (R/susie.R:348, :474, :721), with None for R's NULL and NA. `L=None`
# is R's `min(10, ncol(X))`, and `na_rm` is R's `na.rm`. `seed` and `n_threads` are Python's.
COMMON_DEFAULTS = {
    "L": None,
    "scaled_prior_variance": 0.2,
    "residual_variance": None,
    "prior_weights": None,
    "null_weight": 0.0,
    "standardize": True,
    "estimate_residual_method": "MoM",
    "estimate_prior_variance": True,
    "estimate_prior_method": "optim",
    "prior_variance_grid": None,
    "mixture_weights": None,
    "unmappable_effects": "none",
    "check_null_threshold": 0.0,
    "prior_tol": 1e-9,
    "residual_variance_upperbound": math.inf,
    "model_init": None,
    "s_init": None,
    "coverage": 0.95,
    "min_abs_corr": 0.5,
    "L_greedy": None,
    "greedy_lbf_cutoff": 0.1,
    "tol": None,
    "convergence_method": "elbo",
    "verbose": False,
    "track_fit": False,
    "refine": False,
    "n_purity": "auto",
    "median_abs_corr": None,
    "cs_extension_corr": None,
    "alpha0": None,
    "beta0": None,
    "slot_prior": None,
    "seed": None,
    "n_threads": None,
}
DEFAULTS = {
    pysusie.susie: {
        **COMMON_DEFAULTS,
        "intercept": True,
        "estimate_residual_variance": True,
        "compute_univariate_zscore": False,
        "na_rm": False,
        "max_iter": 100,
        "residual_variance_lowerbound": None,
        "init_only": False,
    },
    pysusie.susie_ss: {
        **COMMON_DEFAULTS,
        "X_colmeans": None,
        "y_mean": None,
        "maf": None,
        "maf_thresh": 0.0,
        "check_input": False,
        "r_tol": 1e-8,
        "estimate_residual_variance": True,
        "residual_variance_lowerbound": 0.0,
        "max_iter": 100,
        "check_prior": False,
        "init_only": False,
    },
    pysusie.susie_rss: {
        **COMMON_DEFAULTS,
        "z": None,
        "R": None,
        "n": None,
        "X": None,
        "bhat": None,
        "shat": None,
        "var_y": None,
        "maf": None,
        "maf_thresh": 0.0,
        "estimate_residual_variance": False,
        "z_method": "wald",
        "residual_variance_lowerbound": 0.0,
        "max_iter": None,
        "R_finite": None,
        "R_mismatch": "none",
        "control": None,
        "check_variant_order": False,
        "init_only": False,
    },
    pysusie.susie_ser: {
        "z": None,
        "bhat": None,
        "shat": None,
        "n": None,
        "var_y": None,
        "prior_variance": 50.0,
        "scaled_prior_variance": 0.2,
        "prior_weights": None,
        "null_weight": 0.0,
        "estimate_prior_method": "optim",
        "check_null_threshold": 0.0,
        "prior_tol": 1e-9,
        "coverage": 0.95,
        "ethres": None,
        "seed": None,
        "n_threads": None,
    },
}
POSITIONAL = {
    pysusie.susie: ["X", "y"],
    pysusie.susie_ss: ["XtX", "Xty", "yty", "n"],
    pysusie.susie_rss: ["z", "R", "n"],
    pysusie.susie_ser: ["z", "bhat", "shat", "n", "var_y"],
}


@pytest.mark.parametrize("function", list(DEFAULTS), ids=lambda f: f.__name__)
def test_every_argument_has_susier_default(function):
    parameters = inspect.signature(function).parameters
    defaults = {
        name: p.default
        for name, p in parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    assert defaults == DEFAULTS[function]
    positional = [n for n, p in parameters.items() if p.kind is p.POSITIONAL_OR_KEYWORD]
    assert positional == POSITIONAL[function]
    rest = [p for n, p in parameters.items() if n not in positional]
    assert all(p.kind is p.KEYWORD_ONLY for p in rest)


# Each fit's arguments that are not options: its data, and what the Python layer handles itself.
NOT_OPTIONS = {
    pysusie.susie: {"X", "y", "init_only", "seed", "n_threads"},
    pysusie.susie_ss: {"XtX", "Xty", "yty", "n", "init_only", "seed", "n_threads"},
    pysusie.susie_rss: {"z", "R", "n", "X", "bhat", "shat", "var_y", "control", "init_only"}
    | {"check_variant_order", "seed", "n_threads"},
    pysusie.susie_rss_lambda: {
        "z",
        "R",
        "n",
        "X",
        "init_only",
        "check_variant_order",
        "seed",
        "n_threads",
    },
    pysusie.susie_ser: {"z", "bhat", "shat", "n", "var_y", "seed", "n_threads"},
}
# The arguments the option dictionary keeps under R's name.
SENT_AS = {"lambda_": "lambda", "na_rm": "na.rm"}


def _sent_options(function, monkeypatch):
    """The option dictionary ``function`` hands the core, on data small enough to reach it."""
    x = np.random.default_rng(1).normal(size=(20, 3))
    y = x @ [1.0, 0.0, 0.0]
    data = {
        pysusie.susie: (x, y),
        pysusie.susie_ss: (x.T @ x, x.T @ y, float(y @ y), 20),
        pysusie.susie_rss: (np.ones(3), np.eye(3)),
        pysusie.susie_rss_lambda: (np.ones(3), np.eye(3)),
        pysusie.susie_ser: (np.ones(3),),
    }[function]
    # susie_rss_lambda() stops on a missing lambda before anything reaches the core.
    given = {"lambda_": 0.1} if function is pysusie.susie_rss_lambda else {}
    sent = []

    def capture(*args):
        sent.extend(a for a in args if isinstance(a, dict) and "estimate_prior_method" in a)
        raise LookupError("captured")

    monkeypatch.setattr(_core, function.__name__, capture)
    with pytest.raises(LookupError, match="captured"):
        function(*data, **given)
    (options,) = sent
    return options


@pytest.mark.parametrize("function", list(NOT_OPTIONS), ids=lambda f: f.__name__)
def test_every_option_reaches_the_core(function, monkeypatch):
    options = set(inspect.signature(function).parameters) - NOT_OPTIONS[function]
    sent = _sent_options(function, monkeypatch)
    assert {SENT_AS.get(name, name) for name in options} - set(sent) == set()


@pytest.mark.parametrize("function", list(NOT_OPTIONS), ids=lambda f: f.__name__)
@needs_parity_harness
def test_signature_defaults_are_the_core_defaults(function):
    # The golden lanes fall back on the core's defaults for an option a case leaves out, so
    # they must be the defaults a Python call sends.
    args = {
        name: p.default
        for name, p in inspect.signature(function).parameters.items()
        if p.default is not p.empty
    }
    entry = function.__name__
    if function is pysusie.susie_rss_lambda:
        options = _fit._rss_lambda_options(args)
    else:
        options = _fit._options(args, entry)
    control = dict(vars(pysusie.susie_rss_control())) if function is pysusie.susie_rss else None
    assert _core._default_options_differ(entry, options, control) is None


def test_control_fields_are_the_options_the_core_reads():
    names = _core.option_names()["susie_rss_control"]
    assert sorted(vars(pysusie.susie_rss_control())) == sorted(names)


def test_control_defaults_are_susie_rss_control():
    assert vars(pysusie.susie_rss_control()) == {
        "mismatch_estimator": "mle",
        "mixture_reference_p": 5e-8,
        "qc_eigen_tol_rel": 1e-3,
        "qc_eigen_tol_abs": 0.0,
        "artifact_threshold": 0.1,
        "sensitivity_threshold": 30.0,
        "r_tol": 1e-8,
        "check_input": False,
        "check_prior": True,
    }


def test_module_lists_its_public_names():
    for name in pysusie.__all__:
        assert hasattr(pysusie, name)


# --- fits ---------------------------------------------------------------------------------------


@needs_fits
@needs_linux_fixtures
def test_default_fits_match_the_oracle():
    for case in ("ibss/ind-priors/sim01-optim", "sumstats/sumstats-fit/ss-default"):
        report = parity.run_case(FIXTURES / case)
        assert report["passed"], report
    report = parity.run_case(FIXTURES / "sumstats/sumstats-fit/rss-z-n")
    assert report["passed"], report


@needs_fits
def test_fit_follows_python_conventions(locus):
    fit = pysusie.susie(locus.X, locus.y, seed=1)
    p = locus.X.shape[1]
    assert fit.alpha.shape == (10, p) and fit.alpha.flags.f_contiguous
    assert not fit.alpha.flags.writeable and not fit.pip.flags.writeable
    assert fit.null_index is None and fit.XtXr is None and fit.Xr is not None
    assert fit.sets.cs is not None
    top = {int(np.argmax(fit.alpha[effect])) for effect in fit.sets.cs_index.tolist()}
    assert top == {3, 17}
    for variables, effect in zip(fit.sets.cs, fit.sets.cs_index.tolist(), strict=True):
        assert int(np.argmax(fit.alpha[effect])) in variables.tolist()
    assert fit.sets.names == tuple(f"L{e + 1}" for e in fit.sets.cs_index.tolist())
    assert fit.sets.purity.shape == (len(fit.sets.cs), 3)
    with pytest.raises(AttributeError):
        fit.sigma2 = 1.0

    assert pysusie.susie(locus.X, locus.y, null_weight=None, seed=1).null_index is None
    with_null = pysusie.susie(locus.X, locus.y, null_weight=0.1, seed=1)
    assert with_null.null_index == p and with_null.alpha.shape == (10, p + 1)


@needs_fits
def test_names_follow_the_inputs(locus):
    names = [f"v{j}" for j in range(locus.X.shape[1])]
    plain = pysusie.susie(locus.X, locus.y, seed=1)
    named = pysusie.susie(pysusie.Named(locus.X, colnames=names), locus.y, seed=1)
    assert plain.variable_names is None and plain.names == {}
    assert named.variable_names == tuple(names)
    assert named.names["pip"] == tuple(names)
    assert_same_fit(plain, named)

    class Frame:
        """What the package reads of a pandas DataFrame."""

        index = range(locus.X.shape[0])
        columns = names

        def to_numpy(self):
            return locus.X

    assert pysusie.susie(Frame(), locus.y, seed=1).variable_names == tuple(names)


@needs_fits
def test_track_fit_counts_effects_and_variables_from_zero(locus):
    fit = pysusie.susie(locus.X, locus.y, track_fit=True, L=3, seed=1)
    effects = fit.trace["effect"]
    assert set(effects["effect"]) == {0, 1, 2}
    assert min(fit.trace["alpha"]["variable"]) >= 0
    assert fit.trace["meta"]["L"] == 3


def test_installed_fit_overloads_cover_keyword_parameters():
    import ast
    from pathlib import Path

    root = Path(pysusie.__file__).parent
    options = {}
    for node in ast.parse((root / "_fit_options.pyi").read_text()).body:
        if isinstance(node, ast.ClassDef):
            fields = {
                item.target.id: ast.unparse(item.annotation)
                for item in node.body
                if isinstance(item, ast.AnnAssign)
            }
            options[node.name] = {**options.get(ast.unparse(node.bases[0]), {}), **fields}
    overloads = {}
    checked = set()
    for node in ast.parse((root / "_fit.py").read_text()).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if any(ast.unparse(decorator) == "overload" for decorator in node.decorator_list):
            annotation = node.args.kwarg.annotation
            if isinstance(annotation, ast.Subscript):
                overloads.setdefault(node.name, []).append(ast.unparse(annotation.slice))
        elif node.name in overloads:
            keywords = {
                arg.arg: ast.unparse(arg.annotation)
                for arg in node.args.kwonlyargs
                if arg.arg != "init_only"
            }
            for option in overloads[node.name]:
                assert options[option] == keywords, node.name
            checked.add(node.name)
    assert checked == {"susie", "susie_ss", "susie_rss", "susie_rss_lambda"}
