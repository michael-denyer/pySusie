//! `susie_rss` with `R_finite` or `R_mismatch`: the sufficient-statistics fit whose SER standard
//! errors are inflated for the uncertainty of the reference LD, and the diagnostics it reports,
//! on one panel or a list of panels.
//!
//! Derived from: susieR 4134b03 `R/rss_mismatch.R` (`compute_R_mismatch_state`,
//! `initialize_R_mismatch`, `fit_R_mismatch`, `make_R_mismatch_ser_model`, `apply_inflation_state`),
//! `R/sufficient_stats_methods.R` (`compute_residuals.ss`, `compute_ser_statistics.ss`,
//! `calculate_posterior_moments.ss`, `loglik.ss`, `Eloglik.ss`,
//! `compute_augmented_eloglik_ss`), `R/ss_mixture_methods.R` (the inflation branch of
//! `compute_residuals.ss_mixture`), `R/iterative_bayesian_stepwise_selection.R`
//! (`ibss_initialize.default`, `ibss_fit`, `ibss_finalize`), `R/model_methods.R`
//! (`check_convergence.default`), `R/susie_track.R` (`make_track_diagnosis`,
//! `make_track_cs_sensitivity`) and `R/susie.R` (`susie_rss`).
//!
//! One behaviour is kept because the code is the oracle: `compute_augmented_eloglik_ss` reads
//! `data$predictor_weights`, which the `ss` data object does not have, so every term of its
//! result is a sum over no values and the expected log-likelihood is `-0`. With inflation active
//! the objective is therefore minus the sum of the KL divergences.

mod finalize;
mod kernels;
mod types;

pub use kernels::BfAttenuation;
pub(crate) use types::MismatchState;
pub use types::{
    InitRecord, LambdaEstimate, MismatchFit, MismatchInit, Region, SerModel, TraceRow,
};

use std::borrow::Cow;

use super::finalize as fit_finalize;
use super::ibss::{Model, SerContext, SerPrior, SerPriorKind, Sink, row, slot_weighted_mean};
use super::panels::MixtureSs;
use super::ser::{SerInput, SerOutput, SerStats, gaussian_ser_lbf, r_max};
use crate::data::messages::{Error, na_condition, stop};
use crate::data::params::{Params, PriorMethod, RMismatch, RssParams};
use crate::data::{Predictor, RssData};
use crate::post::cs::susie_get_cs;
use crate::rmath::NA_REAL;
use crate::rmath::cor::{median, spearman};
use crate::rmath::lapack::Eigen;
use crate::rmath::mat::{Mat, MatRef};
use kernels::{
    InflationInput, QArt, bf_attenuation, estimate_lambda_bias, q_art, ser_ld_coherence,
    shat2_inflation,
};
// lint-allow(iter-reductions): `Product` names R's products in rmath::matprod.
use crate::rmath::matprod::{Operand, Product, product};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// Where the mismatch correction reads the reference panel.
pub(crate) enum Reference<'a> {
    /// The `ss` data of `susie_rss` with one panel.
    Single(&'a RssData<'a>),
    /// The `ss_mixture` data of a list of panels. `compute_residuals.ss_mixture` applies no
    /// `eb_mix` gate, and B and the decomposition follow the panel weights. Only the Gaussian SER
    /// reads this variant: `refuse` stops NIG and SuSiE-inf on a list of panels, where susieR
    /// stops by accident and so gives no inflation to match.
    Panels(&'a MixtureSs<'a>),
}

impl<'a> Reference<'a> {
    fn data(&self) -> &'a RssData<'a> {
        match self {
            Reference::Single(data) => data,
            Reference::Panels(methods) => methods.rss(),
        }
    }

    /// `get_current_R_finite_B(data, model)`, which only the panel weights move.
    fn b(&self) -> f64 {
        match self {
            Reference::Single(data) => data.r_finite_b.expect("built only when R_finite_B is set"),
            Reference::Panels(methods) => methods.r_finite_b(),
        }
    }

    /// The decomposition `get_R_mismatch_eigen` returns.
    fn eigen<P: OracleProfile>(&self) -> Result<Option<Cow<'a, Eigen>>, Error> {
        match self {
            Reference::Single(data) => Ok(data.eigen_r.as_ref().map(Cow::Borrowed)),
            Reference::Panels(methods) => methods.eigen::<P>(),
        }
    }

    /// The rows and columns `keep` of the matrix `compute_ser_ld_coherence` reads.
    fn block<P: OracleProfile>(&self, keep: &[usize]) -> Mat {
        match self {
            Reference::Single(data) => correlation_block::<P>(data, keep),
            Reference::Panels(methods) => methods.coherence_block::<P>(keep),
        }
    }

    /// `data$n - 1`.
    fn nm1(&self) -> f64 {
        self.data().ss.n.value() - 1.0
    }
}

/// The rows and columns `keep` of the correlation matrix, `XtX[keep, keep] / (n - 1)` or
/// `crossprod(X[, keep]) / (n - 1)`.
fn correlation_block<P: OracleProfile>(data: &RssData<'_>, keep: &[usize]) -> Mat {
    let nm1 = data.ss.n.value() - 1.0;
    let k = keep.len();
    let mut block = match &data.ss.predictor {
        Predictor::XtX(xtx) => {
            let mut values = Vec::with_capacity(k * k);
            for &j in keep {
                for &i in keep {
                    values.push(xtx.get(i, j));
                }
            }
            Mat::from_vec(k, k, values).expect("k by k")
        }
        Predictor::X(x) => {
            let view = x.view();
            let mut columns = Vec::with_capacity(view.nrow() * k);
            for &j in keep {
                columns.extend_from_slice(view.col(j));
            }
            let sub = MatRef::new(view.nrow(), k, &columns).expect("the kept columns");
            // lint-allow(iter-reductions): `Product` names R's products in rmath::matprod.
            product::<P>(Product::CrossProd, Operand::Matrix(sub), None, 1)
                .expect("crossprod of one matrix is conformable")
                .z
        }
    };
    for v in block.data_mut() {
        *v /= nm1;
    }
    block
}

pub(super) fn rss_params(params: &Params) -> &RssParams {
    params
        .rss
        .as_ref()
        .expect("summary_stats_constructor sets the mismatch params")
}

/// Evaluate `Q_art` against the cached eigen-decomposition, preserving R's non-conformable stop
/// when a null column extends `r_fit` past `eigen.vectors.nrow()`.
fn eval_q_art<P: OracleProfile>(
    eigen: &Eigen,
    r_fit: &[f64],
    rss: &RssParams,
) -> Result<QArt, Error> {
    if eigen.vectors.nrow() == r_fit.len() {
        return Ok(q_art::<P>(
            &eigen.values,
            eigen.vectors.as_ref(),
            r_fit,
            rss.eig_delta_rel,
            rss.eig_delta_abs,
        ));
    }
    // A null column makes the fitted residual one longer than the cached decomposition,
    // which R meets as soon as some eigenvalue is low and the residual is not negligible.
    let largest = r_max(&eigen.values);
    let delta = r_max(&[rss.eig_delta_abs, rss.eig_delta_rel * largest]);
    let low = eigen.values.iter().filter(|&&d| d <= delta).count();
    let squares: Vec<f64> = r_fit.iter().map(|r| r * r).collect();
    if low > 0 && reduce::sum::<P>(&squares, false) > 1e-12 {
        return Err(stop("non-conformable arguments"));
    }
    Ok(QArt {
        q_art: 0.0,
        evaluable: false,
        low_eigen_count: low,
        eig_delta: delta,
    })
}

/// Build one `R_mismatch_trace` row for `track_fit`.
#[allow(clippy::too_many_arguments)]
fn record_trace_row<P: OracleProfile>(
    sweep: i32,
    init_ser: bool,
    lambda_bias: f64,
    b_corrected: f64,
    model: &Model,
    r_fit: &[f64],
    s_full: &[f64],
    art: &QArt,
    artifact_flag: bool,
) -> TraceRow {
    let (r2, s_keep): (Vec<f64>, Vec<f64>) = r_fit
        .iter()
        .zip(s_full)
        .filter(|(r, s)| r.is_finite() && s.is_finite() && **s > f64::EPSILON)
        .map(|(r, s)| (r * r, *s))
        .unzip();
    let or_na = |v: &[f64], stat: fn(&[f64]) -> f64| {
        if v.is_empty() { NA_REAL } else { stat(v) }
    };
    let mean = |v: &[f64]| reduce::mean::<P>(v, false);
    let varies = |v: &[f64]| reduce::sd::<P>(v, false) > 0.0;
    let cor_r2_s = if r2.len() > 1 && varies(&r2) && varies(&s_keep) {
        spearman::<P>(&r2, &s_keep)
    } else {
        NA_REAL
    };
    TraceRow {
        sweep,
        init_ser,
        lambda_bias,
        b_corrected,
        sigma2: model.sigma2,
        n_effects: model.alpha.nrow() as i32,
        n_nonzero_lbf: model
            .lbf
            .iter()
            .filter(|v| v.is_finite() && **v > 0.0)
            .count() as i32,
        mean_r2: or_na(&r2, mean),
        median_r2: or_na(&r2, median::<P>),
        max_r2: or_na(&r2, r_max),
        mean_s: or_na(&s_keep, mean),
        median_s: or_na(&s_keep, median::<P>),
        max_s: or_na(&s_keep, r_max),
        cor_r2_s,
        q_art: art.q_art,
        artifact_flag,
        low_eigen_count: art.low_eigen_count as i32,
    }
}

/// The mismatch correction of a fit with `R_finite` or `R_mismatch`: the `shat2` inflation
/// before each SER, the Bayes-factor attenuation after it, the one-effect start, and the
/// `lambda_bias` refit at the end of each sweep. In R it is a branch of `compute_residuals.ss` and
/// `compute_residuals.ss_mixture`, and steps of `ibss_initialize` and `ibss_fit`. The loop builds
/// one from [`super::ibss::DataMethods::mismatch_ref`], owns only its diagnostic state, and passes
/// a transient [`Reference`] at each call point so `DataMethods` can mutate cleanly without
/// `RefCell`.
#[derive(Clone)]
pub(crate) struct Mismatch {
    state: MismatchState,
}

impl Mismatch {
    pub(crate) fn new(reference: &Reference<'_>) -> Mismatch {
        let b = reference.b();
        let active = reference.data().r_mismatch != RMismatch::None;
        Mismatch {
            state: MismatchState {
                lambda: active.then_some(LambdaEstimate {
                    lambda_bias: 0.0,
                    b_corrected: b,
                }),
                ..MismatchState::default()
            },
        }
    }

    /// `compute_R_mismatch_state(data, params, model)`: the region-level `lambda_bias` and the
    /// `Q_art` diagnostic from the fitted residual.
    fn region_fit<P: OracleProfile>(
        &mut self,
        reference: &Reference<'_>,
        params: &Params,
        model: &Model,
        init_ser: bool,
    ) -> Result<(), Error> {
        let rss = rss_params(params);
        if rss.r_mismatch == RMismatch::None {
            return Ok(());
        }
        if !model.sigma2.is_finite() || model.sigma2 <= f64::EPSILON {
            return Ok(());
        }
        let nm1 = reference.nm1();
        if !nm1.is_finite() || nm1 <= 0.0 {
            return Ok(());
        }
        // b_full <- colSums(sw * alpha * mu): the sparse effects, without theta.
        let b_full = fit_finalize::sparse_effect::<P>(model);
        let fitted = &model.fitted;
        let root = nm1.sqrt();
        let r_fit: Vec<f64> = reference
            .data()
            .ss
            .xty
            .data
            .iter()
            .zip(fitted)
            .map(|(y, f)| (y - f) / root)
            .collect();
        let products: Vec<f64> = b_full.iter().zip(fitted).map(|(b, f)| b * f).collect();
        let v_g = {
            let sum = reduce::sum::<P>(&products, false);
            if sum.is_nan() || sum > 0.0 { sum } else { 0.0 }
        };
        let s_full: Vec<f64> = fitted.iter().map(|f| f * f / nm1 + v_g).collect();
        let lambda_bias = estimate_lambda_bias::<P>(
            &r_fit,
            &s_full,
            model.sigma2,
            reference.b(),
            rss.r_mismatch_method,
        )?;

        let eigen = reference.eigen::<P>()?.ok_or_else(|| {
            stop(
                "R_mismatch requires data$eigen_R; summary_stats_constructor should have cached \
                 it.",
            )
        })?;
        let art = eval_q_art::<P>(&eigen, &r_fit, rss)?;
        let b_corrected = 1.0 / (1.0 / reference.b() + lambda_bias);
        let artifact_flag = art.evaluable && art.q_art > rss.artifact_threshold;
        let state = &mut self.state;
        state.lambda = Some(LambdaEstimate {
            lambda_bias,
            b_corrected,
        });
        state.region = Some(Region {
            method: rss.r_mismatch_method,
            q_art: art.q_art,
            artifact_evaluable: art.evaluable,
            artifact_flag,
            low_eigen_count: art.low_eigen_count,
            low_eigen_fraction: art.low_eigen_count as f64 / eigen.values.len() as f64,
            eig_delta: art.eig_delta,
        });
        if params.track_fit {
            let sweep = state.trace.len() as i32 + 1;
            state.trace.push(record_trace_row::<P>(
                sweep,
                init_ser,
                lambda_bias,
                b_corrected,
                model,
                &r_fit,
                &s_full,
                &art,
                artifact_flag,
            ));
        }
        Ok(())
    }

    /// `compute_shat2_inflation` for effect `at.l`'s update, as `compute_residuals.ss` leaves it
    /// on the model. On the ash path the variance scale is built from `b_minus_l + theta` and
    /// `XtXr_without_l + XtX_theta`, since the residual has theta removed.
    pub(crate) fn inflate<P: OracleProfile>(
        &self,
        reference: &Reference<'_>,
        input: &SerInput<'_>,
        at: &SerContext<'_>,
    ) -> Option<Vec<f64>> {
        // Panel fits at the variance floor leave the last inflation on the model.
        if matches!(reference, Reference::Panels(_)) && input.residual_variance <= f64::EPSILON {
            return self.state.inflation.clone();
        }
        let total = fit_finalize::sparse_effect::<P>(at.model);
        let with_theta: Vec<f64>;
        let (b_minus_l, fitted) = match reference {
            Reference::Panels(_) => {
                // compute_residuals.ss_mixture uses `w * (a * m)` and has no ash branch.
                let (alpha, mu) = (row(&at.model.alpha, at.l), row(&at.model.mu, at.l));
                let sw_l = at.model.slot.as_ref().map(|slot| slot.weights[at.l]);
                let mean_l: Vec<f64> = alpha
                    .iter()
                    .zip(&mu)
                    .map(|(a, m)| sw_l.map_or(a * m, |w| w * (a * m)))
                    .collect();
                let b_minus_l: Vec<f64> = (0..total.len()).map(|j| total[j] - mean_l[j]).collect();
                (b_minus_l, at.fitted_without_l)
            }
            Reference::Single(_) => {
                // compute_residuals.ss uses `w * a * m` parenthesization and builds SuSiE-ash's
                // variance scale from b_minus_l + theta and XtXr_without_l + XtX_theta.
                let mean_l = slot_weighted_mean(at.model, at.l);
                let mut b_minus_l: Vec<f64> =
                    (0..total.len()).map(|j| total[j] - mean_l[j]).collect();
                let fitted = match at.model.unmappable.ash() {
                    Some(ash) => {
                        for (b, t) in b_minus_l.iter_mut().zip(&ash.theta) {
                            *b += t;
                        }
                        with_theta = at
                            .fitted_without_l
                            .iter()
                            .zip(&ash.theta_fit)
                            .map(|(f, t)| f + t)
                            .collect();
                        &with_theta[..]
                    }
                    None => at.fitted_without_l,
                };
                (b_minus_l, fitted)
            }
        };
        self.inflation_from::<P>(
            reference,
            fitted,
            &b_minus_l,
            input.residuals,
            input.residual_variance,
        )
    }

    /// `compute_shat2_inflation(data, model, XtXr_without_l, b_minus_l, r)` at `sigma2`.
    fn inflation_from<P: OracleProfile>(
        &self,
        reference: &Reference<'_>,
        fitted_without_l: &[f64],
        b_minus_l: &[f64],
        residuals: &[f64],
        sigma2: f64,
    ) -> Option<Vec<f64>> {
        let lambda_bias = self.state.lambda.map_or(0.0, |l| l.lambda_bias);
        let data = reference.data();
        shat2_inflation::<P>(&InflationInput {
            fitted_without_l,
            b_minus_l,
            residuals,
            sigma2,
            nm1: reference.nm1(),
            b: reference.b(),
            lambda_bias,
            // Single-panel `ss` applies the eb_mix gate; `ss_mixture` never does.
            mode: match reference {
                Reference::Single(_) => data.r_mismatch,
                Reference::Panels(_) => RMismatch::Eb,
            },
            z_marginal: &data.z_marginal.data,
            z_ref: data.eb_mix_z_ref,
        })
    }

    /// The stops `compute_residuals` reaches before an effect's update, at the model's `sigma2`.
    /// `compute_mixture_gate` stops on a `z_ref` that is not finite, which the smallest
    /// `mixture_reference_p` gives, once `eb_mix` has a positive `lambda_bias` to gate.
    pub(crate) fn check_residuals(
        &self,
        reference: &Reference<'_>,
        sigma2: f64,
    ) -> Result<(), Error> {
        // compute_residuals.ss_mixture tests `model$sigma2 > .Machine$double.eps`.
        if sigma2.is_nan() {
            return Err(na_condition());
        }
        let Reference::Single(data) = reference else {
            return Ok(());
        };
        let lambda_bias = self.state.lambda.map_or(0.0, |l| l.lambda_bias);
        let gated =
            data.r_mismatch == RMismatch::EbMix && lambda_bias > 0.0 && sigma2 > f64::EPSILON;
        if gated && !data.eb_mix_z_ref.is_finite() {
            return Err(stop(
                "z_ref must be a single nonnegative finite numeric value.",
            ));
        }
        Ok(())
    }

    /// Leaves an update's inflation on the model as `model$shat2_inflation`, after its
    /// regression and [`Self::record`].
    pub(crate) fn keep(&mut self, inflation: Option<Vec<f64>>) {
        self.state.inflation = inflation;
    }

    /// `compute_residuals` on the `inf` path: the inflation from `fitted`, the data's product with
    /// `b_minus_l`, its residual `X'y - fitted` and the model's `sigma2`.
    pub(crate) fn inf_inflation<P: OracleProfile>(
        &self,
        reference: &Reference<'_>,
        b_minus_l: &[f64],
        fitted: &[f64],
        sigma2: f64,
    ) -> Option<Vec<f64>> {
        let residuals: Vec<f64> = reference
            .data()
            .ss
            .xty
            .data
            .iter()
            .zip(fitted)
            .map(|(y, f)| y - f)
            .collect();
        self.inflation_from::<P>(reference, fitted, b_minus_l, &residuals, sigma2)
    }

    /// `record_R_bf_attenuation` after the update of effect `l` of `l_count`, for the inflation
    /// on `input`, on the log Bayes factors `loglik()` computed: at `v_init`, the effect's `V`
    /// before the update, under EM, whose update follows `loglik()`, and otherwise at the `V` the
    /// regression returned. `loglik_mixture()` records none.
    pub(crate) fn record(
        &mut self,
        l: usize,
        l_count: usize,
        input: &SerInput<'_>,
        prior: &SerPrior<'_>,
        v_init: f64,
        out: &SerOutput,
    ) {
        let Some(infl) = input.inflation else {
            return;
        };
        let SerPriorKind::Scalar { method, .. } = prior.kind else {
            return;
        };
        let v = if method == PriorMethod::Em {
            v_init
        } else {
            out.v
        };
        let stats = SerStats::of(input);
        let lbf = gaussian_ser_lbf(&stats.betahat, &stats.shat2, v);
        if let Some(atten) = bf_attenuation(&stats.betahat, &stats.shat2, infl, &lbf, v) {
            let state = &mut self.state;
            let p = atten.len();
            let matrix = state.attenuation.get_or_insert_with(|| {
                Mat::from_vec(l_count, p, vec![NA_REAL; l_count * p]).expect("L by p")
            });
            for (j, value) in atten.iter().enumerate() {
                matrix.data_mut()[l + j * l_count] = *value;
            }
        }
    }

    /// Whether a cold `ibss_initialize` ends with one update of effect 1, as
    /// `initialize_R_mismatch` does.
    pub(crate) fn init_update(
        &self,
        reference: &Reference<'_>,
        params: &Params,
        model: &Model,
    ) -> bool {
        rss_params(params).r_mismatch.starts_with_ser(reference.b()) && model.alpha.nrow() >= 1
    }

    /// The rest of `initialize_R_mismatch`, after effect 1's update.
    pub(crate) fn after_init_update<P: OracleProfile>(
        &mut self,
        reference: &Reference<'_>,
        params: &Params,
        model: &Model,
        ctx: &mut Sink<'_>,
    ) -> Result<(), Error> {
        let data = reference.data();
        let alpha = row(&model.alpha, 0);
        let sets = fit_finalize::ss_cs_corr(&data.ss, params)
            .map(|corr| {
                susie_get_cs::<P>(
                    MatRef::new(1, alpha.len(), &alpha).expect("one row"),
                    Some(&model.v[..1]),
                    model.null_column(),
                    Some(corr),
                    &fit_finalize::cs_options(params, false),
                    ctx.rng
                        .as_deref_mut()
                        .expect("mismatch initialization runs on the caller's stream"),
                    ctx.log,
                )
            })
            .transpose()
            .map_err(fit_finalize::post_error)?;
        self.state.ser = Some(SerModel {
            alpha,
            mu: row(&model.mu, 0),
            mu2: row(&model.mu2, 0),
            lbf: model.lbf[0],
            lbf_variable: row(&model.lbf_variable, 0),
            v: model.v[0],
            kl: model.kl[0],
            sigma2: model.sigma2,
            pi: model.pi.clone(),
            null_index: model.null_index,
            z: data.z_marginal.clone(),
            sets,
            // R's SER list has no null_weight, so assign_names keeps the column's own name.
            variable_names: data.ss.predictor.matrix().colnames().cloned(),
        });
        self.region_fit::<P>(reference, params, model, true)?;
        let coherence = match rss_params(params).r_mismatch {
            RMismatch::Eb | RMismatch::EbMix => {
                ser_ld_coherence::<P>(&row(&model.alpha, 0), &model.pi.data, |keep| {
                    reference.block::<P>(keep)
                })
            }
            _ => 1.0,
        };
        let state = &mut self.state;
        let lambda_bias = coherence * state.lambda.map_or(0.0, |l| l.lambda_bias);
        if let Some(est) = &mut state.lambda {
            est.lambda_bias = lambda_bias;
        }
        state.init = Some(InitRecord {
            ld_coherence: coherence,
            lambda_bias,
            q_art: state.region.as_ref().map_or(NA_REAL, |r| r.q_art),
            artifact_flag: state.region.as_ref().map(|r| r.artifact_flag),
        });
        Ok(())
    }

    /// `fit_R_mismatch` at the end of `ibss_fit`, and the change in `lambda_bias` it leaves for
    /// the convergence check.
    pub(crate) fn end_of_sweep<P: OracleProfile>(
        &mut self,
        reference: &Reference<'_>,
        params: &Params,
        model: &Model,
    ) -> Result<(), Error> {
        let old = self.state.lambda.map(|l| l.lambda_bias);
        self.region_fit::<P>(reference, params, model, false)?;
        let state = &mut self.state;
        let new = state.lambda.map(|l| l.lambda_bias);
        if old.is_some() || new.is_some() {
            let diff = (new.unwrap_or(0.0) - old.unwrap_or(0.0)).abs();
            state.lambda_bias_diff = Some(diff);
        }
        Ok(())
    }

    /// `model$lambda_bias`.
    pub(crate) fn lambda_bias(&self) -> Option<f64> {
        self.state.lambda.map(|l| l.lambda_bias)
    }

    /// `model$runtime$lambda_bias_diff`, which holds convergence back while it exceeds `tol`.
    pub(crate) fn lambda_bias_diff(&self) -> Option<f64> {
        self.state.lambda_bias_diff
    }

    /// `model$shat2_inflation` as the last effect update left it.
    pub(crate) fn inflation(&self) -> Option<&[f64]> {
        self.state.inflation.as_deref()
    }

    /// The mismatch fields of the model, for `ibss_finalize`.
    pub(crate) fn take(self) -> MismatchState {
        self.state
    }
}
