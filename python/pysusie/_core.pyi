"""Type stubs for the compiled ``pysusie._core`` PyO3 extension module.

``python/tests/test_core_stub.py`` checks the functions and classes here against the compiled
module, and the keys and value types of each outcome type against a call's dictionary.

A function typed to return an ``Outcome`` returns a dictionary with ``status``, ``error`` and
``messages``. ``status`` is ``"ok"``, ``"stop"``, ``"invalid"``, ``"unsupported"`` or
``"panic"``, ``error`` is the error's text, and ``messages`` holds what R would raise, in order.
The other keys of an outcome are there only when ``status`` is ``"ok"``, except ``handled``,
which ``FitOutcome`` describes.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, Literal, TypeAlias, TypedDict, TypeVar

import numpy as np
from numpy.typing import NDArray
from typing_extensions import NotRequired

from pysusie._marshal import MatPayload
from pysusie._types import CredibleSets
from pysusie._warnings import Message

_T = TypeVar("_T")

# What a fit shares beyond its data, as ``_marshal._control`` builds it: the seed, the thread
# budget, and None, False or True for no parity capture, the layout only, or the layout and
# the SER trace.
Control: TypeAlias = tuple[int, int | None, bool | None]

NA_REAL: float
TIER_A_PLATFORM: bool
ARMADILLO_REFUSAL: str | None

class Outcome(TypedDict):
    status: str
    error: str
    messages: list[Message]

class ValueOutcome(Outcome, Generic[_T]):
    value: _T

class FitPayload(TypedDict):
    """A fit as the fields of ``SusieFit``, with ``r_fields`` for a parity capture."""

    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    V: np.ndarray
    KL: np.ndarray
    lbf: np.ndarray
    lbf_variable: np.ndarray
    sigma2: float
    pi: np.ndarray
    null_index: int | None
    Xr: np.ndarray | None
    XtXr: np.ndarray | None
    converged: bool
    convergence_reason: str | None
    elbo: np.ndarray | None
    niter: int | None
    X_column_scale_factors: np.ndarray | None
    intercept: float
    fitted: np.ndarray | None
    sets: CredibleSets | None
    pip: np.ndarray
    z: np.ndarray | None
    trace: Mapping[str, Any] | None
    variable_names: tuple[str, ...] | None
    names: Mapping[str, tuple[str, ...]]
    mismatch: Mapping[str, Any] | None
    R_finite_diagnostics: Mapping[str, Any] | None
    rv: np.ndarray | None
    yy_residual: float | None
    lbf_grid: tuple[np.ndarray, ...] | None
    slot_weights: np.ndarray | None
    c_hat: np.ndarray | None
    C_hat: float | None
    a_beta: float | None
    b_beta: float | None
    a_g: float | None
    b_g: float | None
    tau2: float | None
    theta: np.ndarray | None
    omega_var: np.ndarray | None
    XtOmegay: np.ndarray | None
    ash_pi: np.ndarray | None
    omega_weights: np.ndarray | None
    single_panel_fits: list[FitPayload | None] | None
    Z: np.ndarray | None
    zbar: np.ndarray | None
    diag_postb2: np.ndarray | None
    null_weight: float | None
    pve_adjustment: np.ndarray | None
    r_fields: NotRequired[list[tuple[str, str]]]

# What ``_codec`` builds for the core to read. A vector is contiguous float64, a matrix is what
# ``_marshal._matrix`` returns, and an ``Any`` is the caller's own value, which the core checks.

class SetsFields(TypedDict):
    """A ``CredibleSets``. The last three are None when ``cs`` is."""

    purity_columns: Any
    requested_coverage: Any
    cs: Any
    cs_index: Any
    coverage: np.ndarray | None
    purity: MatPayload | None

class FitFields(TypedDict):
    """The fields of a ``SusieFit`` the getters read."""

    intercept: Any
    alpha: MatPayload
    mu: MatPayload
    mu2: MatPayload
    V: np.ndarray | None
    null_index: Any
    X_column_scale_factors: np.ndarray | None
    fitted: np.ndarray | None
    slot_weights: np.ndarray | None
    theta: np.ndarray | None
    sets: SetsFields | None
    pip: np.ndarray | None
    lbf: np.ndarray | None

class TraitFields(TypedDict):
    """The fields of a ``SusieFit`` ``susie_post_outcome_configuration`` reads."""

    alpha: MatPayload | None
    lbf_variable: MatPayload | None
    cs_index: Any

class SerModelFields(TypedDict):
    """``R_finite_diagnostics["ser_model"]``, with ``pi`` and ``z`` beside their names."""

    null_index: Any
    null_index_is_integer: Any
    variable_names: Any
    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    lbf: Any
    lbf_variable: np.ndarray
    V: Any
    KL: Any
    sigma2: Any
    pi: tuple[np.ndarray, Any]
    z: tuple[np.ndarray, Any]
    sets: SetsFields | None

class StartFields(TypedDict):
    """The fields of a ``model_init``, with ``V`` and ``sigma2`` beside R's storage mode."""

    V: tuple[np.ndarray, str] | None
    sigma2: tuple[np.ndarray, str] | None
    pi: np.ndarray | None
    ser_model: SerModelFields | None
    R_mismatch_init: Any
    alpha: MatPayload
    mu: MatPayload
    mu2: MatPayload

class FitOutcome(Outcome):
    """``handled`` comes with a fit that ran or stopped, whatever its status, and not after a
    panic or a failed ``prepare``. ``ser_trace`` and ``seed_after`` come with a parity capture."""

    handled: NotRequired[dict[str, str]]
    fit: FitPayload
    ser_trace: NotRequired[list[tuple[Any, ...]]]
    seed_after: NotRequired[list[int]]

class PreparedOutcome(Outcome):
    prepared: PreparedHandle

class SlotPriorOutcome(Outcome):
    """The Beta-Binomial fields or the Gamma-Poisson fields, as the family has them."""

    a_beta: NotRequired[float]
    b_beta: NotRequired[float]
    ab_was_default: NotRequired[bool]
    C: NotRequired[float]
    nu: NotRequired[float]
    nu_was_default: NotRequired[bool]
    update_schedule: NotRequired[str]

class ModelOutcome(Outcome):
    model: IbssModel

class ObjectiveOutcome(Outcome):
    objective: float

class VarianceOutcome(Outcome):
    variance: float

class InitOutcome(Outcome):
    alpha: NDArray[np.float64]
    mu: NDArray[np.float64]
    mu2: NDArray[np.float64]

class RegressionOutcome(Outcome):
    betahat: NDArray[np.float64]
    sebetahat: NDArray[np.float64]
    residuals: NDArray[np.float64] | None

class MarginalOutcome(Outcome):
    Bhat: NDArray[np.float64]
    Shat: NDArray[np.float64]

class SuffStatOutcome(Outcome):
    XtX: NDArray[np.float64]
    Xty: NDArray[np.float64]
    yty: float
    n: int
    y_mean: float
    X_colmeans: NDArray[np.float64]

class EigenOutcome(Outcome):
    values: NDArray[np.float64]
    vectors: NDArray[np.float64]

class KrigingTable(TypedDict):
    z: NDArray[np.float64]
    condmean: NDArray[np.float64]
    condvar: NDArray[np.float64]
    z_std_diff: NDArray[np.float64]
    logLR: NDArray[np.float64]

class KrigingOutcome(Outcome):
    conditional_dist: KrigingTable
    names: list[str] | None

class SamplesOutcome(Outcome):
    b: NDArray[np.float64]
    gamma: NDArray[np.float64]
    seed_after: list[int]

class SetsOutcome(Outcome):
    sets: CredibleSets

class NoCorrelation(Outcome):
    kind: Literal["na"]

class MaxCorrelation(Outcome):
    kind: Literal["max"]
    value: float

class CorrelationMatrix(Outcome):
    kind: Literal["matrix"]
    value: NDArray[np.float64]

CorrelationOutcome: TypeAlias = NoCorrelation | MaxCorrelation | CorrelationMatrix

class SummaryOutcome(Outcome):
    vars: list[tuple[int, float, int | None]]
    cs: list[tuple[int, float, float, float, list[int]]] | None

class Configuration(TypedDict):
    """``susiex`` or ``coloc_pairwise``, as the configuration has one or the other."""

    trait_names: list[str]
    method: str
    prob_thresh: float
    single_effect_lfsr_cutoff: float
    susiex: NotRequired[list[dict[str, Any]]]
    coloc_pairwise: NotRequired[dict[str, Any]]
    handle: OutcomeHandle

class ConfigurationSummary(TypedDict):
    susiex: dict[str, Any] | None
    coloc_pairwise: dict[str, Any] | None
    susiex_n_total: int
    susiex_n_kept: int
    coloc_n_total: int
    coloc_n_kept: int
    prob_thresh: float
    ambiguous_lower: float
    signal_only: bool
    color: bool | str
    text: str
    text_color: str

class MrAshOutcome(Outcome):
    beta: NDArray[np.float64]
    sigma2: float
    pi: NDArray[np.float64]
    iter: int
    varobj: NDArray[np.float64]
    intercept: float
    X: NDArray[np.float64]
    scaled_center: list[float] | None
    scaled_scale: list[float] | None
    y: NDArray[np.float64]
    has_z: bool
    ZtZiZX: NDArray[np.float64]
    ZtZiZy: float
    w: NDArray[np.float64]
    sa2: NDArray[np.float64]
    update_order: tuple[list[int], int]
    terminated: str

class FullPosteriorOutcome(Outcome):
    phi: NDArray[np.float64]
    m: NDArray[np.float64]
    s2: NDArray[np.float64]

class MrAshRssOutcome(Outcome):
    mu1: NDArray[np.float64]
    sigma2_1: NDArray[np.float64]
    w1: NDArray[np.float64]
    sigma2_e: float
    w0: NDArray[np.float64]
    ELBO: float
    iter: int
    varobj: NDArray[np.float64]
    hit_max_iter: bool

class PreparedHandle:
    @property
    def kind(self) -> str: ...
    @property
    def L(self) -> float: ...

class IbssModel:
    @property
    def alpha(self) -> NDArray[np.float64]: ...
    @property
    def mu(self) -> NDArray[np.float64]: ...
    @property
    def mu2(self) -> NDArray[np.float64]: ...
    @property
    def V(self) -> NDArray[np.float64]: ...
    @property
    def KL(self) -> NDArray[np.float64]: ...
    @property
    def sigma2(self) -> float: ...
    @property
    def fitted(self) -> NDArray[np.float64]: ...
    @property
    def pi(self) -> NDArray[np.float64]: ...
    def replace(
        self,
        *,
        alpha: NDArray[np.float64] | None = None,
        mu: NDArray[np.float64] | None = None,
        mu2: NDArray[np.float64] | None = None,
        V: Sequence[float] | None = None,
        KL: Sequence[float] | None = None,
        pi: Sequence[float] | None = None,
    ) -> IbssModel: ...

class SerStatistics:
    def __init__(
        self,
        betahat: Sequence[float],
        shat2: Sequence[float],
        moments_betahat: Sequence[float] | None = None,
    ) -> None: ...
    @property
    def betahat(self) -> NDArray[np.float64]: ...
    @property
    def shat2(self) -> NDArray[np.float64]: ...
    @property
    def moments_betahat(self) -> NDArray[np.float64]: ...

class OutcomeHandle:
    def configuration(self) -> Configuration: ...
    def __copy__(self) -> OutcomeHandle: ...
    def __deepcopy__(self, _memo: Any) -> OutcomeHandle: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    def summary(self, args: Mapping[str, Any]) -> ValueOutcome[ConfigurationSummary]: ...

def _unpickle_outcome_handle(state: tuple[Any, ...]) -> OutcomeHandle: ...
def _prior_hook(
    prepared: PreparedHandle,
    model: IbssModel,
    stats: SerStatistics,
    effect: int,
    variance: float,
    post: bool,
) -> VarianceOutcome: ...
def ibss_initialize(prepared: PreparedHandle, control: Control) -> ModelOutcome: ...
def ibss_finalize(
    prepared: PreparedHandle,
    model: IbssModel,
    niter: int | None,
    control: Control,
) -> FitOutcome: ...
def get_objective(prepared: PreparedHandle, model: IbssModel) -> ObjectiveOutcome: ...
def susie_workhorse(
    prepared: PreparedHandle,
    control: Control,
    pre: Callable[..., Any] | None = None,
    post: Callable[..., Any] | None = None,
) -> FitOutcome: ...
def susie(
    x: Any,
    y: Any,
    y_is_column: bool,
    options: Mapping[str, Any],
    control: Control,
    prepare: bool = False,
) -> FitOutcome | PreparedOutcome: ...
def susie_ss(
    xtx: Any,
    xty: Any,
    yty: float,
    n: Any,
    options: Mapping[str, Any],
    control: Control,
    prepare: bool = False,
) -> FitOutcome | PreparedOutcome: ...
def susie_rss(
    data: Mapping[str, Any],
    options: Mapping[str, Any],
    rss_control: Mapping[str, Any],
    control: Control,
    prepare: bool = False,
) -> FitOutcome | PreparedOutcome: ...
def susie_rss_lambda(
    data: Mapping[str, Any],
    options: Mapping[str, Any],
    control: Control,
    prepare: bool = False,
) -> FitOutcome | PreparedOutcome: ...
def susie_ser(
    data: Mapping[str, Any],
    options: Mapping[str, Any],
    control: Control,
) -> FitOutcome: ...
def require_lambda(lambda_: Any) -> Outcome: ...
def univariate_regression(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    z: Any,
    args: Mapping[str, Any],
) -> RegressionOutcome: ...
def calc_z(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    center: bool,
    scale: bool,
) -> ValueOutcome[NDArray[np.float64]]: ...
def compute_marginal_bhat_shat(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    predictor_weights: Any,
    sigma2: float | None,
) -> MarginalOutcome: ...
def compute_suff_stat(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    standardize: bool,
) -> SuffStatOutcome: ...
def is_symmetric_matrix(x: Any) -> ValueOutcome[bool]: ...
def _block_ascent_change(previous: float, current: float) -> tuple[float, float]: ...
def eigen_symmetric(r: Any) -> EigenOutcome: ...
def estimate_s_rss(
    z: Any,
    r: Any,
    eigen: Any,
    n: float | None,
    r_tol: float,
    method: str,
) -> ValueOutcome[float]: ...
def kriging_rss(
    z: Any,
    r: Any,
    eigen: Any,
    n: float | None,
    r_tol: float,
    s: float | None,
    seed: int,
) -> KrigingOutcome: ...
def posterior_samples(
    fit: FitFields, num_samples: int, seed: int, state: Sequence[int] | None
) -> SamplesOutcome: ...
def cs_attainable(
    fit: FitFields,
    coverage: float,
    ethres: float | None,
    dedup: bool,
) -> SetsOutcome: ...
def cs_correlation(
    fit: FitFields, corr: tuple[str, Any] | None, max: bool
) -> CorrelationOutcome: ...
def coef(fit: FitFields) -> ValueOutcome[NDArray[np.float64]]: ...
def predict(
    fit: FitFields, newx: Any, newx_is_vector: bool = False
) -> ValueOutcome[NDArray[np.float64] | None]: ...
def predict_type(
    kind: Any, newx_given: bool
) -> ValueOutcome[Literal["response", "coefficients"]]: ...
def posterior_mean(fit: FitFields, prior_tol: float) -> ValueOutcome[NDArray[np.float64]]: ...
def posterior_sd(fit: FitFields, prior_tol: float) -> ValueOutcome[NDArray[np.float64]]: ...
def pip(
    fit: FitFields, prune_by_cs: bool, prior_tol: float
) -> ValueOutcome[NDArray[np.float64]]: ...
def cs(
    fit: FitFields,
    corr: tuple[str, Any] | None,
    args: Mapping[str, Any],
    seed: int,
    state: Sequence[int] | None,
) -> SetsOutcome: ...
def lfsr(fit: FitFields) -> ValueOutcome[NDArray[np.float64]]: ...
def objective(
    elbo: NDArray[np.float64], last_only: bool, warning_tol: float
) -> ValueOutcome[NDArray[np.float64]]: ...
def summary(fit: FitFields) -> SummaryOutcome: ...
def outcome_configuration(
    input: Sequence[tuple[str | None, TraitFields | None]],
    args: Mapping[str, Any],
) -> ValueOutcome[Configuration | None]: ...
def susie_auto(
    x: Any,
    y: Any,
    auto: Mapping[str, Any],
    options: Mapping[str, Any],
    control: Control,
) -> FitOutcome: ...
def susie_trendfilter(
    y: Any,
    order: int,
    use_mad: bool,
    options: Mapping[str, Any],
    control: Control,
    prepare: bool = False,
) -> FitOutcome | PreparedOutcome: ...
def susie_init_coef(
    coef_index: Sequence[int | None], coef_value: Sequence[float], p: float
) -> InitOutcome: ...
def slot_prior(spec: Mapping[str, Any]) -> SlotPriorOutcome: ...
def rss_control(control: Mapping[str, Any]) -> Outcome: ...
def option_names() -> dict[str, list[str]]: ...
def mr_ash(
    x: Any,
    y: Sequence[float],
    args: Mapping[str, Any],
) -> MrAshOutcome: ...
def mr_ash_predict(
    beta: Sequence[float],
    intercept: float,
    newx: Any,
    newx_is_vector: bool = False,
) -> ValueOutcome[NDArray[np.float64]]: ...
def mr_ash_full_posterior(args: Mapping[str, Any]) -> FullPosteriorOutcome: ...
def univar_order(x: Any, y: Sequence[float]) -> ValueOutcome[list[int]]: ...
def absolute_order(beta: Sequence[float]) -> list[int]: ...
def path_order(coefficients: Any) -> ValueOutcome[list[int]]: ...
def mr_ash_rss(r: Any, args: Mapping[str, Any]) -> MrAshRssOutcome: ...

# Only in a build with the parity-harness feature, for the tests and tools/parity_py.
def _panic_probe() -> FitOutcome: ...
def _max_threads(n_threads: int | None = None) -> int: ...
def r_kinds() -> list[str]: ...
def _default_options_differ(
    entry: str, options: Mapping[str, Any], control: Mapping[str, Any] | None = None
) -> str | None: ...
def parity_compare(
    golden_dir: str, actual_dir: str, ignore_message_prefixes: Sequence[str]
) -> str: ...
def _arma_reset() -> None: ...
def _arma_random_order(p: int, numiter: int) -> list[int]: ...
