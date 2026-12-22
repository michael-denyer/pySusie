"""``_core.pyi`` against the compiled module: the names and signatures it declares, and the keys
of the outcome dictionaries the module returns.

The stub is hand-written, so these tests are what keep it true. They read it with ``ast``,
because its ``TypedDict`` classes exist only for the type checker.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from conftest import REPO, make_locus, needs_fits

import pysusie as sr
from pysusie import _codec, _core, _marshal

STUB = ast.parse((REPO / "python" / "pysusie" / "_core.pyi").read_text())

# Registered only with the parity-harness feature, which the development wheel has and the
# released wheel does not.
PARITY_ONLY = frozenset(
    {
        "_panic_probe",
        "_max_threads",
        "r_kinds",
        "_default_options_differ",
        "parity_compare",
        "_arma_reset",
        "_arma_random_order",
    }
)


def _is_typed_dict(node: ast.ClassDef, typed_dicts: set[str]) -> bool:
    return any(isinstance(b, ast.Name) and b.id in {"TypedDict", *typed_dicts} for b in node.bases)


def _stub_tables() -> tuple[dict[str, ast.ClassDef], dict[str, ast.expr], dict[str, ast.AST]]:
    """The stub's TypedDicts, its type aliases, and everything else it declares, by name."""
    typed_dicts: dict[str, ast.ClassDef] = {}
    aliases: dict[str, ast.expr] = {}
    runtime: dict[str, ast.AST] = {}
    for node in STUB.body:
        if isinstance(node, ast.ClassDef):
            if _is_typed_dict(node, set(typed_dicts)):
                typed_dicts[node.name] = node
            else:
                runtime[node.name] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if ast.unparse(node.annotation) == "TypeAlias":
                assert node.value is not None
                aliases[node.target.id] = node.value
            else:
                runtime[node.target.id] = node
        elif isinstance(node, ast.FunctionDef):
            runtime[node.name] = node
    return typed_dicts, aliases, runtime


TYPED_DICTS, ALIASES, RUNTIME = _stub_tables()
FUNCTIONS = {
    name: node
    for name, node in RUNTIME.items()
    if isinstance(node, ast.FunctionDef) and hasattr(_core, name)
}
CLASSES = {name: node for name, node in RUNTIME.items() if isinstance(node, ast.ClassDef)}


# --- names and signatures -------------------------------------------------------------------


def _stub_parameters(function: ast.FunctionDef, method: bool) -> list[tuple[str, Any, Any]]:
    args = function.args
    positional = [(a, inspect.Parameter.POSITIONAL_ONLY) for a in args.posonlyargs]
    positional += [(a, inspect.Parameter.POSITIONAL_OR_KEYWORD) for a in args.args]
    defaults = [inspect.Parameter.empty] * (len(positional) - len(args.defaults))
    defaults += [ast.literal_eval(d) for d in args.defaults]
    parameters = [(a.arg, kind, d) for (a, kind), d in zip(positional, defaults)]
    if args.vararg is not None:
        parameters.append(
            (args.vararg.arg, inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.empty)
        )
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        default = inspect.Parameter.empty if d is None else ast.literal_eval(d)
        parameters.append((a.arg, inspect.Parameter.KEYWORD_ONLY, default))
    if args.kwarg is not None:
        parameters.append((args.kwarg.arg, inspect.Parameter.VAR_KEYWORD, inspect.Parameter.empty))
    # pyo3 makes self positional-only; the stub's self is the bound object either way.
    return parameters[1:] if method else parameters


def _module_parameters(signature: inspect.Signature, method: bool) -> list[tuple[str, Any, Any]]:
    parameters = [(p.name, p.kind, p.default) for p in signature.parameters.values()]
    return parameters[1:] if method else parameters


def _is_property(function: ast.FunctionDef) -> bool:
    return any(ast.unparse(d) == "property" for d in function.decorator_list)


def test_the_stub_declares_what_the_module_registers():
    module = {name for name in dir(_core) if not name.startswith("__")}
    parity = hasattr(_core, "parity_compare")
    assert PARITY_ONLY <= set(RUNTIME)
    expected = set(RUNTIME) if parity else set(RUNTIME) - PARITY_ONLY
    assert sorted(module - expected) == [], "registered in _core but not declared in _core.pyi"
    assert sorted(expected - module) == [], "declared in _core.pyi but not registered in _core"


@pytest.mark.parametrize("name", list(FUNCTIONS))
def test_a_function_has_the_parameters_the_stub_declares(name):
    actual = _module_parameters(inspect.signature(getattr(_core, name)), method=False)
    assert actual == _stub_parameters(FUNCTIONS[name], method=False)


@pytest.mark.parametrize("name", list(CLASSES))
def test_a_class_has_the_members_the_stub_declares(name):
    node = CLASSES[name]
    cls = getattr(_core, name)
    members = {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)}
    # A pyo3 class registers its constructor as __new__; the stub declares it as __init__.
    constructor = members.pop("__init__", None)
    assert (constructor is not None) == ("__new__" in vars(cls))
    if constructor is not None:
        actual = _module_parameters(inspect.signature(cls), method=False)
        assert actual == _stub_parameters(constructor, method=True)
    public = {m for m in vars(cls) if not m.startswith("__")}
    assert public == {m for m in members if not m.startswith("__")}
    for member, function in members.items():
        attribute = inspect.getattr_static(cls, member)
        if _is_property(function):
            # A getter has no signature to compare; that it is a data descriptor is the check.
            assert inspect.isdatadescriptor(attribute), member
            continue
        actual = _module_parameters(inspect.signature(attribute), method=True)
        assert actual == _stub_parameters(function, method=True), member


# --- outcome keys ---------------------------------------------------------------------------


def _fields(name: str) -> dict[str, tuple[ast.expr, bool]]:
    """A TypedDict's keys, with their annotations and whether each is required, bases first."""
    node = TYPED_DICTS[name]
    fields: dict[str, tuple[ast.expr, bool]] = {}
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id in TYPED_DICTS:
            fields.update(_fields(base.id))
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            annotation, required = item.annotation, True
            if (
                isinstance(annotation, ast.Subscript)
                and ast.unparse(annotation.value) == "NotRequired"
            ):
                annotation, required = annotation.slice, False
            fields[item.target.id] = (annotation, required)
    return fields


# The classes an annotation's name stands for, where the name is not a TypedDict or an alias.
# float takes an int as well, as a type checker does.
_CLASSES: dict[str, tuple[type, ...]] = {
    "float": (float, int),
    "int": (int,),
    "bool": (bool,),
    "str": (str,),
    "CredibleSets": (sr.CredibleSets,),
    "IbssModel": (_core.IbssModel,),
    "PreparedHandle": (_core.PreparedHandle,),
    "OutcomeHandle": (_core.OutcomeHandle,),
}
# _warnings.Message, which the stub imports.
_MESSAGE = ast.parse("tuple[str, str]", mode="eval").body


def _problems(value: Any, annotation: ast.expr, bound: dict[str, ast.expr], at: str) -> list[str]:
    """How ``value`` breaks ``annotation``: a missing or undeclared key, or a wrong type."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        left = _problems(value, annotation.left, bound, at)
        right = _problems(value, annotation.right, bound, at)
        return left + right if left and right else []
    if isinstance(annotation, ast.Constant) and annotation.value is None:
        return [] if value is None else [f"{at}: expected None, got {type(value).__name__}"]
    text = ast.unparse(annotation)
    if text == "Any":
        return []
    if text == "np.ndarray":
        return _instance(value, (np.ndarray,), at)
    if isinstance(annotation, ast.Name):
        name = annotation.id
        if name in bound:
            return _problems(value, bound[name], {}, at)
        if name in ALIASES:
            return _problems(value, ALIASES[name], bound, at)
        if name in TYPED_DICTS:
            return _typed_dict_problems(value, name, {}, at)
        if name == "Message":
            return _problems(value, _MESSAGE, bound, at)
        assert name in _CLASSES, f"{at}: the test cannot check the annotation {text}"
        return _instance(value, _CLASSES[name], at)
    assert isinstance(annotation, ast.Subscript), f"{at}: the test cannot check {text}"
    head, args = ast.unparse(annotation.value), annotation.slice
    items = args.elts if isinstance(args, ast.Tuple) else [args]
    if head in TYPED_DICTS:
        (generic,) = [b for b in TYPED_DICTS[head].bases if isinstance(b, ast.Subscript)]
        assert isinstance(generic.slice, ast.Name)
        return _typed_dict_problems(value, head, {generic.slice.id: args}, at)
    if head == "NDArray":
        return _instance(value, (np.ndarray,), at)
    if head == "Literal":
        allowed = [ast.literal_eval(item) for item in items]
        return [] if value in allowed else [f"{at}: {value!r} is not one of {allowed}"]
    if head == "list":
        return _instance(value, (list,), at) or _each(value, items[0], bound, at)
    if head == "tuple":
        if problems := _instance(value, (tuple,), at):
            return problems
        if len(items) == 2 and isinstance(items[1], ast.Constant) and items[1].value is ...:
            return _each(value, items[0], bound, at)
        if len(value) != len(items):
            return [f"{at}: expected {len(items)} items, got {len(value)}"]
        return [
            p
            for i, (v, a) in enumerate(zip(value, items))
            for p in _problems(v, a, bound, f"{at}[{i}]")
        ]
    assert head in ("dict", "Mapping"), f"{at}: the test cannot check {text}"
    if problems := _instance(value, (dict,), at):
        return problems
    return [p for k, v in value.items() for p in _problems(v, items[1], bound, f"{at}[{k!r}]")]


def _instance(value: Any, classes: tuple[type, ...], at: str) -> list[str]:
    # A bool is an int to isinstance, and not to the stub.
    if isinstance(value, classes) and not (isinstance(value, bool) and bool not in classes):
        return []
    return [f"{at}: {type(value).__name__} is not {' or '.join(c.__name__ for c in classes)}"]


def _each(values: Any, annotation: ast.expr, bound: dict[str, ast.expr], at: str) -> list[str]:
    return [p for i, v in enumerate(values) for p in _problems(v, annotation, bound, f"{at}[{i}]")]


def _typed_dict_problems(value: Any, name: str, bound: dict[str, ast.expr], at: str) -> list[str]:
    if not isinstance(value, dict):
        return [f"{at}: expected the dictionary {name}, got {type(value).__name__}"]
    fields = _fields(name)
    required = {key for key, (_, needed) in fields.items() if needed}
    if "status" in fields and value.get("status") != "ok":
        # A failed call returns only the keys every Outcome has.
        required &= set(_fields("Outcome"))
    problems = [f"{at}: {name} has no key {key!r}" for key in sorted(required - set(value))]
    problems += [
        f"{at}: {name} does not declare {key!r}" for key in sorted(set(value) - set(fields))
    ]
    for key in sorted(set(value) & set(fields)):
        problems += _problems(value[key], fields[key][0], bound, f"{at}[{key!r}]")
    return problems


def _outcome_functions() -> set[str]:
    """The ``_core`` functions whose return type names a TypedDict or a type alias."""
    outcomes = set()
    for name, function in FUNCTIONS.items():
        assert function.returns is not None
        names = {n.id for n in ast.walk(function.returns) if isinstance(n, ast.Name)}
        if names & (TYPED_DICTS.keys() | ALIASES.keys()):
            outcomes.add(name)
    return outcomes


def test_only_option_names_returns_an_untyped_dictionary():
    # A function typed as a plain dictionary would escape the key check below.
    plain = {
        name
        for name, function in FUNCTIONS.items()
        if function.returns is not None
        and ast.unparse(function.returns).split("[")[0] in ("dict", "Mapping")
    }
    assert plain == {"option_names"}


def test_the_fit_payload_holds_the_fields_of_susie_fit():
    fields = _fields("FitPayload")
    declared = {f.name: f.type for f in dataclasses.fields(sr.SusieFit)}
    assert set(fields) == {*declared, "r_fields"}
    assert not fields["r_fields"][1]
    for name, annotation in declared.items():
        if name != "single_panel_fits":
            assert ast.unparse(fields[name][0]) == annotation, name
    assert ast.unparse(fields["single_panel_fits"][0]) == "list[FitPayload | None] | None"


class _Recorder:
    """Wraps each ``_core`` function that returns an outcome, and keeps what it returned."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: dict[str, list[Any]] = {}
        for name in _outcome_functions():
            monkeypatch.setattr(_core, name, self._wrap(name, getattr(_core, name)))

    def _wrap(self, name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            outcome = function(*args, **kwargs)
            self.calls.setdefault(name, []).append(outcome)
            return outcome

        return recorded


def _every_outcome_call() -> None:
    """One call through the package to each ``_core`` function that returns an outcome."""
    locus = make_locus(3, n=60, p=20)
    X, y, R, z, n = locus.X, locus.y, locus.R, locus.z, locus.n
    fit = sr.susie(X, y, L=3)
    assert fit.sets is not None and fit.sets.cs is not None and len(fit.sets.cs) > 1
    sr.susie(X, y, L=2, track_fit=True, compute_univariate_zscore=True)
    stats = sr.compute_suff_stat(X, y)
    ss = sr.susie_ss(stats.XtX, stats.Xty, stats.yty, stats.n, L=2)
    with _marshal._raw():
        sr.susie(X, y, L=2)
    with pytest.raises(ValueError):
        sr.susie(X, y, L=2, prior_weights=np.zeros(X.shape[1]))
    with pytest.raises(ValueError):
        sr.susie(X, y, L=2, init_only=True, prior_weights=np.zeros(X.shape[1]))
    sr.susie_rss(z, R, n=n, L=2)
    sr.susie_rss(z, sr.LD(R), n=n, L=2, R_finite=200)
    sr.susie_rss_lambda(z, R, lambda_=0.1, L=2)
    sr.susie_ser(z=z)
    sr.susie_auto(X, y)
    sr.susie_trendfilter(y, order=0)
    sr.susie_init_coef([0], [0.5], 3)
    sr.slot_prior_betabinom()
    sr.slot_prior_poisson(C=2)
    sr.susie_rss_control()
    sr.susie(X, y, L=2, slot_prior=sr.slot_prior_poisson(C=2))

    prepared = sr.susie(X, y, L=2, init_only=True)
    model = sr.ibss_initialize(prepared.data, prepared.params)
    sr.get_objective(prepared.data, prepared.params, model)
    sr.ibss_finalize(prepared.data, prepared.params, model)
    hooks = sr.PriorHooks(sr.pre_loglik_prior_hook, sr.post_loglik_prior_hook)
    sr.susie_workhorse(prepared.data, prepared.params, hooks=hooks)

    sr.coef(fit)
    sr.predict(fit, X)
    sr.predict(fit, type="coefficients")
    sr.susie_get_pip(fit)
    sr.susie_get_cs(fit, X=X)
    sr.susie_get_posterior_mean(fit)
    sr.susie_get_posterior_sd(fit)
    sr.susie_get_lfsr(fit)
    sr.susie_get_objective(fit)
    sr.summary(fit)
    sr.susie_get_posterior_samples(fit, 2, seed=1)
    sr.susie_get_cs_attainable(fit)
    sr.get_cs_correlation(fit, X=X)
    sr.get_cs_correlation(fit, X=X, max=True)
    # The package answers None itself for a fit with one set or none, so call the core.
    _core.cs_correlation(_codec.encode_fit(sr.susie(X, y, L=1)), None, False)
    sr.predict(ss)

    sr.univariate_regression(X, y)
    sr.calc_z(X, y)
    sr.compute_marginal_bhat_shat(X, y)
    sr.is_symmetric_matrix(R)
    ld = sr.LD(R)
    sr.estimate_s_rss(z, ld, n)
    sr.kriging_rss(z, ld, n)

    other = sr.susie(X, y + X[:, 5], L=3)
    sr.susie_post_outcome_configuration([fit, other])
    sr.susie_post_outcome_configuration([fit, other], method="coloc_pairwise")

    sr.univar_order(X, y)
    sr.path_order(np.asfortranarray(np.arange(24.0).reshape(12, 2)))
    if _core.ARMADILLO_REFUSAL is None:
        ash = sr.mr_ash(X, y)
        ash.predict(X)
        sr.get_full_posterior(ash)
        stat = sr.univariate_regression(X, y)
        sr.mr_ash_rss(stat.betahat, stat.sebetahat, R, None, n, [0.0, 0.1, 1.0], [0.5, 0.25, 0.25])
        sr.susie(X, y, L=2, unmappable_effects="ash")
    if hasattr(_core, "_panic_probe"):
        _core._panic_probe()


# Calls _every_outcome_call cannot make on a platform that refuses Armadillo's code.
ARMADILLO = frozenset({"mr_ash", "mr_ash_predict", "mr_ash_full_posterior", "mr_ash_rss"})


@needs_fits
@pytest.mark.filterwarnings("ignore::pysusie.SusieWarning")
def test_every_outcome_has_the_keys_its_type_declares(monkeypatch):
    recorder = _Recorder(monkeypatch)
    _every_outcome_call()
    problems = []
    for name, outcomes in sorted(recorder.calls.items()):
        returns = FUNCTIONS[name].returns
        assert returns is not None
        for i, outcome in enumerate(outcomes):
            problems += _problems(outcome, returns, {}, f"{name} call {i}")
    assert problems == []
    unreached = _outcome_functions() - set(recorder.calls)
    if _core.ARMADILLO_REFUSAL is not None:
        unreached -= ARMADILLO
    assert sorted(unreached) == [], "add a call to _every_outcome_call"


@needs_fits
def test_an_outcome_handle_returns_the_keys_its_type_declares():
    locus = make_locus(3, n=60, p=20)
    fits = [sr.susie(locus.X, locus.y, L=3), sr.susie(locus.X, locus.y + locus.X[:, 5], L=3)]
    handle = sr.susie_post_outcome_configuration(fits)._handle
    members = {f.name: f for f in CLASSES["OutcomeHandle"].body if isinstance(f, ast.FunctionDef)}
    for name, outcome in [
        ("configuration", handle.configuration()),
        ("summary", handle.summary({})),
    ]:
        returns = members[name].returns
        assert returns is not None
        assert _problems(outcome, returns, {}, name) == []
