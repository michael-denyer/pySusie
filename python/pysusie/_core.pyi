"""Type stubs for the compiled ``pysusie._core`` PyO3 extension module."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

NA_REAL: float
TIER_A_PLATFORM: bool
ARMADILLO_REFUSAL: str | None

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
    def configuration(self) -> dict[str, Any]: ...
    def __copy__(self) -> OutcomeHandle: ...
    def __deepcopy__(self, memo: Any) -> OutcomeHandle: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    def summary(self, args: Mapping[str, Any]) -> dict[str, Any]: ...

def _unpickle_outcome_handle(state: tuple[Any, ...]) -> OutcomeHandle: ...
def _prior_hook(
    prepared: PreparedHandle,
    model: IbssModel,
    stats: SerStatistics,
    effect: int,
    variance: float,
    post: bool,
) -> dict[str, Any]: ...
def ibss_initialize(prepared: PreparedHandle, control: Any) -> dict[str, Any]: ...
def ibss_finalize(
    prepared: PreparedHandle,
    model: IbssModel,
    niter: int | None,
    control: Any,
) -> dict[str, Any]: ...
def get_objective(prepared: PreparedHandle, model: IbssModel) -> dict[str, Any]: ...
def susie_workhorse(
    prepared: PreparedHandle,
    control: Any,
    pre: Callable[..., Any] | None = None,
    post: Callable[..., Any] | None = None,
) -> dict[str, Any]: ...
def susie(
    x: Any,
    y: Any,
    y_is_column: bool,
    options: Mapping[str, Any],
    control: Any,
    prepare: bool = False,
) -> dict[str, Any]: ...
def susie_ss(
    xtx: Any,
    xty: Any,
    yty: float,
    n: Any,
    options: Mapping[str, Any],
    control: Any,
    prepare: bool = False,
) -> dict[str, Any]: ...
def susie_rss(
    data: Mapping[str, Any],
    options: Mapping[str, Any],
    rss_control: Mapping[str, Any],
    control: Any,
    prepare: bool = False,
) -> dict[str, Any]: ...
def susie_rss_lambda(
    data: Mapping[str, Any],
    options: Mapping[str, Any],
    control: Any,
    prepare: bool = False,
) -> dict[str, Any]: ...
def susie_ser(
    data: Mapping[str, Any],
    options: Mapping[str, Any],
    control: Any,
) -> dict[str, Any]: ...
def require_lambda(lambda_: Any) -> dict[str, Any]: ...
def univariate_regression(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    z: Any,
    args: Mapping[str, Any],
) -> dict[str, Any]: ...
def calc_z(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    center: bool,
    scale: bool,
) -> dict[str, Any]: ...
def compute_marginal_bhat_shat(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    predictor_weights: Any,
    sigma2: float | None,
) -> dict[str, Any]: ...
def compute_suff_stat(
    x: Any,
    y: Any,
    y_is_matrix: bool,
    standardize: bool,
) -> dict[str, Any]: ...
def is_symmetric_matrix(x: Any) -> dict[str, Any]: ...
def _block_ascent_change(previous: float, current: float) -> tuple[float, float]: ...
def eigen_symmetric(r: Any) -> dict[str, Any]: ...
def estimate_s_rss(
    z: Any,
    r: Any,
    eigen: Any,
    n: float | None,
    r_tol: float,
    method: str,
) -> dict[str, Any]: ...
def kriging_rss(
    z: Any,
    r: Any,
    eigen: Any,
    n: float | None,
    r_tol: float,
    s: float | None,
    seed: int,
) -> dict[str, Any]: ...
def posterior_samples(
    fit: Any, num_samples: int, seed: int, state: Sequence[int] | None
) -> dict[str, Any]: ...
def cs_attainable(
    fit: Any,
    coverage: float,
    ethres: float | None,
    dedup: bool,
) -> dict[str, Any]: ...
def cs_correlation(fit: Any, corr: tuple[str, Any] | None, max: bool) -> dict[str, Any]: ...
def coef(fit: Any) -> dict[str, Any]: ...
def predict(fit: Any, newx: Any, newx_is_vector: bool = False) -> dict[str, Any]: ...
def predict_type(kind: Any, newx_given: bool) -> dict[str, Any]: ...
def posterior_mean(fit: Any, prior_tol: float) -> dict[str, Any]: ...
def posterior_sd(fit: Any, prior_tol: float) -> dict[str, Any]: ...
def pip(fit: Any, prune_by_cs: bool, prior_tol: float) -> dict[str, Any]: ...
def cs(
    fit: Any,
    corr: tuple[str, Any] | None,
    args: Mapping[str, Any],
    seed: int,
    state: Sequence[int] | None,
) -> dict[str, Any]: ...
def lfsr(fit: Any) -> dict[str, Any]: ...
def objective(elbo: NDArray[np.float64], last_only: bool, warning_tol: float) -> dict[str, Any]: ...
def summary(fit: Any) -> dict[str, Any]: ...
def outcome_configuration(
    input: Sequence[Any],
    args: Mapping[str, Any],
) -> dict[str, Any]: ...
def susie_auto(
    x: Any,
    y: Any,
    auto: Mapping[str, Any],
    options: Mapping[str, Any],
    control: Any,
) -> dict[str, Any]: ...
def susie_trendfilter(
    y: Any,
    order: int,
    use_mad: bool,
    options: Mapping[str, Any],
    control: Any,
    prepare: bool = False,
) -> dict[str, Any]: ...
def susie_init_coef(
    coef_index: Sequence[int | None], coef_value: Sequence[float], p: float
) -> dict[str, Any]: ...
def slot_prior(spec: Mapping[str, Any]) -> dict[str, Any]: ...
def rss_control(control: Mapping[str, Any]) -> dict[str, Any]: ...
def option_names() -> dict[str, list[str]]: ...
def mr_ash(
    x: Any,
    y: Sequence[float],
    args: Mapping[str, Any],
) -> dict[str, Any]: ...
def mr_ash_predict(
    beta: Sequence[float],
    intercept: float,
    newx: Any,
    newx_is_vector: bool = False,
) -> dict[str, Any]: ...
def mr_ash_full_posterior(args: Mapping[str, Any]) -> dict[str, Any]: ...
def univar_order(x: Any, y: Sequence[float]) -> dict[str, Any]: ...
def absolute_order(beta: Sequence[float]) -> list[int]: ...
def path_order(coefficients: Any) -> dict[str, Any]: ...
def mr_ash_rss(r: Any, args: Mapping[str, Any]) -> dict[str, Any]: ...
