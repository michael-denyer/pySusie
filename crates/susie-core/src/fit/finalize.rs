//! The end of a fit: null effects trimmed, then the intercept, fitted values, credible sets,
//! PIPs and variable names.
//!
//! Derived from: susieR 4134b03 `R/model_methods.R` (`trim_null_effects.default`),
//! `R/iterative_bayesian_stepwise_selection.R` (`ibss_finalize`), `R/generic_methods.R`
//! (`get_total_effect`, `cleanup_model.default`), `R/susie_utils.R` (`assign_names`) and
//! `R/individual_data_methods.R` (`get_scale_factors.individual`, `get_intercept.individual`,
//! `get_fitted.individual`, `get_cs.individual`, `get_zscore.individual`,
//! `get_variable_names.individual`,
//! `cleanup_model.individual`) and `R/sufficient_stats_methods.R` (`get_scale_factors.ss`,
//! `get_intercept.ss`, `get_cs.ss`, `get_variable_names.ss`), outside `R_finite_diagnostics`.
//! On the ash path `get_fitted.individual` adds `X_theta`.

use super::ash::AshFit;
use super::ibss::{FitContext, Fitted, Model, slot_weighted};
use super::inf::InfFit;
use super::mismatch::MismatchFit;
use super::slot::{SlotFit, SlotState};
use super::track::{self, Track};
use crate::data::messages;
use crate::data::params::Params;
use crate::data::trend::TrendFilterData;
use crate::data::{
    ColMeans, Error, IndividualData, Predictor, RNum, Response, SsData, Vector, XMatrix,
};
use crate::post::cs::{CsCorr, CsOptions, susie_get_cs};
use crate::post::pip::susie_get_pip;
use crate::post::{CredibleSets, FitView, PostError};
use crate::rmath::NA_REAL;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::stats::univariate::calc_z;

/// The model's fitted values, under the name R gives them.
#[derive(Clone, Debug, PartialEq)]
pub enum FittedField {
    /// `Xr`, n values, for individual data.
    Xr(Vec<f64>),
    /// `XtXr`, p values, for sufficient statistics.
    XtXr(Vec<f64>),
    /// No field: `cleanup_model.rss_lambda` removes the RSS-lambda fit's `Rz`.
    None,
}

/// The fields a NIG residual-variance fit adds to [`SusieFit`].
#[derive(Clone, Debug, PartialEq)]
pub struct NigFit {
    /// Each effect's posterior mean of the residual variance. `v` is already multiplied by it.
    pub rv: Vec<f64>,
    /// The residual sum of squares without the last effect updated, for sufficient statistics.
    pub yy_residual: Option<f64>,
}

/// Mutually-exclusive `unmappable_effects` fields on [`SusieFit`].
#[derive(Clone, Debug, Default, PartialEq)]
pub enum UnmappableFit {
    #[default]
    None,
    /// `tau2`, `theta` and, on individual data, `omega_var` and `XtOmegay` (`"inf"`).
    Inf(InfFit),
    /// `tau2`, `theta` and `ash_pi` (`"ash"` / `"ash_filter_archived"`).
    Ash(AshFit),
}

impl UnmappableFit {
    pub fn inf(&self) -> Option<&InfFit> {
        match self {
            UnmappableFit::Inf(f) => Some(f),
            _ => None,
        }
    }

    pub fn inf_mut(&mut self) -> Option<&mut InfFit> {
        match self {
            UnmappableFit::Inf(f) => Some(f),
            _ => None,
        }
    }

    pub fn ash(&self) -> Option<&AshFit> {
        match self {
            UnmappableFit::Ash(f) => Some(f),
            _ => None,
        }
    }

    pub fn theta(&self) -> Option<&[f64]> {
        match self {
            UnmappableFit::Inf(f) => Some(&f.theta),
            UnmappableFit::Ash(f) => Some(&f.theta),
            UnmappableFit::None => None,
        }
    }
}

/// What `susie()`, `susie_ss()`, `susie_rss()` and `susie_ser()` return, in the order of R's list.
#[derive(Clone, Debug, PartialEq)]
pub struct SusieFit {
    /// L by p, as are `mu`, `mu2` and `lbf_variable`.
    pub alpha: Mat,
    pub mu: Mat,
    pub mu2: Mat,
    pub v: Vec<f64>,
    pub kl: Vec<f64>,
    pub lbf: Vec<f64>,
    pub lbf_variable: Mat,
    pub sigma2: f64,
    pub pi: Vector<'static>,
    /// `0`, or the 1-based null column with the storage type of `data$p`.
    pub null_index: RNum,
    pub fitted_field: FittedField,
    pub converged: bool,
    /// One p by K matrix per effect, for a fit with a `prior_variance_grid`: each variable's
    /// log Bayes factor at each of the K prior variances, from that effect's last update.
    /// Trimming a null effect leaves its matrix as it is.
    pub lbf_grid: Option<Vec<Mat>>,
    /// What a `slot_prior` adds: each effect's probability of being active, their sum, and the
    /// family's own parameters.
    pub slot: Option<SlotFit>,
    /// Present only when the alpha and PIP check converged.
    pub convergence_reason: Option<String>,
    /// The objective after each iteration.
    pub elbo: Vec<f64>,
    /// `fit$niter`: `None` where R has `NA_integer_`, from `ibss_finalize` without `iter`.
    pub niter: Option<i32>,
    /// `attr(XtX, "scaled:scale")`, absent for the data of a list of `R` panels, whose `XtX`
    /// has no such attribute.
    pub x_column_scale_factors: Option<Vector<'static>>,
    /// NA for sufficient statistics without `y_mean` and `X_colmeans`.
    pub intercept: f64,
    /// Named by `names(y)`, else by `rownames(X)`. Absent for sufficient statistics.
    pub fitted: Option<Vector<'static>>,
    pub sets: Option<CredibleSets>,
    /// Without the null column, and named like the variables.
    pub pip: Vector<'static>,
    /// The univariate z-scores, with `compute_univariate_zscore`, or the unadjusted input z-scores
    /// of `susie_ser`.
    pub z: Option<Vector<'static>>,
    /// Whether R returns `z` as a p by 1 matrix, which it does when `y` was a one-column
    /// matrix.
    pub z_is_column: bool,
    /// `colnames(alpha)`, which `mu`, `mu2` and `lbf_variable` share: `colnames(X)` with `"null"`
    /// for the null column.
    pub variable_names: Option<Vec<String>>,
    /// The fitting history, with `track_fit`.
    pub trace: Option<Track>,
    /// What `R_finite` and `R_mismatch` add, for a `susie_rss` fit that sets either.
    pub mismatch: Option<MismatchFit>,
    /// NIG posterior residual variance summary, present for NIG fits.
    pub nig: Option<NigFit>,
    /// Mutually-exclusive `unmappable_effects` output (`None`, `Inf`, or `Ash`).
    pub unmappable: UnmappableFit,
    /// What the data of a list of panels leaves on the model, for the joint fit of the panels
    /// and for the fit of a list of one panel. `ibss_finalize` adds `omega_weights` after
    /// `trace` when the weights moved.
    pub mixture: Option<MixtureFit>,
    /// What `susie_rss` adds at the end of a fit to a list of panels.
    pub panels: Option<PanelFit>,
    /// What `susie_ser` adds to a one-effect fit, and whose presence selects `susie_ser`'s R field
    /// order.
    pub ser: Option<SerFit>,
}

/// The fields `susie_ser()` leaves on its `susie` object beyond the common ones.
#[derive(Clone, Debug, PartialEq)]
pub struct SerFit {
    /// `model$null_weight`: `None` is R's `NULL` (present in the list when `null_weight = 0`).
    pub null_weight: Option<f64>,
    /// `model$pve_adjustment`: present when `n` was supplied, with `z`'s names.
    pub pve_adjustment: Option<Vector<'static>>,
}

/// The fields `ss_mixture`'s methods leave on the model.
#[derive(Clone, Debug, PartialEq)]
pub struct MixtureFit {
    /// `Z`, `zbar` and `diag_postb2`, the posterior summaries on the z-score scale after the last
    /// effect update.
    pub z: Mat,
    pub zbar: Vec<f64>,
    pub diag_postb2: Vec<f64>,
    /// `omega`, the panel weights, once updated, as R stores them: not rescaled.
    pub omega: Option<Vec<f64>>,
    /// `R_finite_B`, which the weight updates set to the reference size of the current mixture
    /// when each panel has its own size.
    pub r_finite_b: Option<f64>,
    /// `omega_converged`, which R adds once the weights stop moving.
    pub omega_converged: bool,
}

/// The fields a `susie_rss` fit to a list of panels ends with.
#[derive(Clone, Debug, PartialEq)]
pub struct PanelFit {
    /// The weights of the panels in the reference the final fit used, for two panels or more.
    pub omega_weights: Option<Vec<f64>>,
    /// One fit per panel, `None` where that panel's fit stopped.
    pub single_panel_fits: Vec<Option<SusieFit>>,
}

impl SusieFit {
    /// Credible sets retained by the fit, including the empty slice when get_cs was skipped.
    pub fn credible_sets(&self) -> &[crate::post::cs::CredibleSet] {
        self.sets.as_ref().map_or(&[], |s| s.sets.as_slice())
    }

    /// The fields the getters of [`crate::post`] read, borrowed from this fit.
    pub fn view(&self) -> FitView<'_> {
        let null = self.null_index.value();
        FitView {
            alpha: self.alpha.as_ref(),
            mu: self.mu.as_ref(),
            mu2: self.mu2.as_ref(),
            v: Some(&self.v),
            lbf: &self.lbf,
            null_index: (null != 0.0).then(|| null as usize - 1),
            elbo: &self.elbo,
            niter: self.niter,
            sigma2: self.sigma2,
            intercept: Some(self.intercept),
            x_column_scale_factors: self.x_column_scale_factors.as_ref().map(|v| &v.data[..]),
            fitted: self.fitted.as_ref().map(|f| &f.data[..]),
            sets: self.sets.as_ref(),
            pip: &self.pip.data,
            slot_weights: self.slot.as_ref().map(|slot| &slot.weights[..]),
            theta: self.unmappable.theta(),
        }
    }
}

/// `trim_null_effects.default`: an effect whose prior variance is below `prior_tol` becomes the
/// null effect, with alpha set to the prior weights.
pub(crate) fn trim_null_effects(params: &Params, model: &mut Model) {
    let (l, p) = (model.alpha.nrow(), model.alpha.ncol());
    let null: Vec<usize> = (0..l)
        .filter(|&k| model.v[k] < params.convergence.prior_tol)
        .collect();
    for k in null {
        model.v[k] = 0.0;
        model.lbf[k] = 0.0;
        model.kl[k] = 0.0;
        for j in 0..p {
            let at = k + j * l;
            model.alpha.data_mut()[at] = model.pi.data[j];
            model.mu.data_mut()[at] = 0.0;
            model.mu2.data_mut()[at] = 0.0;
            model.lbf_variable.data_mut()[at] = 0.0;
        }
    }
}

/// The error of a getter as a fit reports it: susieR's own stops keep their text, and the
/// departures from susieR become [`Error::Invalid`].
pub fn post_error(e: PostError) -> Error {
    Error::from(e)
}

/// What a data type contributes to `ibss_finalize`.
pub(crate) struct Finish<'a> {
    /// `get_scale_factors(data, params)`.
    pub scale_factors: Vector<'static>,
    /// `get_intercept(data, params, model)`.
    pub intercept: f64,
    /// `get_fitted(data, params, model)`.
    pub fitted: Option<Vector<'static>>,
    /// What `get_cs` passes to `susie_get_cs` for purity.
    pub corr: Option<CsCorr<'a>>,
    /// `susie_get_cs`'s `check_symmetric`.
    pub check_symmetric: bool,
    /// The names `get_variable_names` assigns.
    pub colnames: Option<Vec<String>>,
    /// Which field of the fit holds the model's fitted values.
    pub fitted_field: fn(Vec<f64>) -> FittedField,
}

/// `colSums(sw * alpha * mu)`, the sparse effects, where `sw` is 1 without a slot prior.
pub(crate) fn sparse_effect<P: OracleProfile>(model: &Model) -> Vec<f64> {
    reduce::col_sums::<P>(slot_weighted(model, &model.mu).as_ref(), false)
}

/// `get_total_effect(model)`: `colSums(sw * alpha * mu)`, where `sw` is 1 without a slot prior,
/// plus `theta` on the `inf` and ash paths.
pub(crate) fn total_effect<P: OracleProfile>(model: &Model) -> Vec<f64> {
    let mut total = sparse_effect::<P>(model);
    if let Some(theta) = model.unmappable.theta() {
        for (t, th) in total.iter_mut().zip(theta) {
            *t += th;
        }
    }
    total
}

pub(crate) fn cs_options(params: &Params, check_symmetric: bool) -> CsOptions {
    CsOptions {
        coverage: params.coverage,
        min_abs_corr: params.min_abs_corr,
        median_abs_corr: params.median_abs_corr,
        n_purity: params.n_purity,
        check_symmetric,
        cs_extension_corr: params.cs_extension_corr,
        ..CsOptions::default()
    }
}

/// `ibss_finalize(data, params, model, elbo, iter)` from the credible sets on, followed by the
/// cleanup of the model's working fields. `z` is left for the caller.
pub(crate) fn finish<P: OracleProfile>(
    params: &Params,
    model: Model,
    fitted: Fitted,
    parts: Finish<'_>,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let Fitted {
        elbo,
        niter,
        mut snapshots,
        lambda_bias,
        mismatch: _,
        mixture,
    } = fitted;
    let null_column = model.null_column();
    let sets = parts
        .corr
        .map(|corr| {
            susie_get_cs::<P>(
                model.alpha.as_ref(),
                Some(&model.v),
                null_column,
                Some(corr),
                &cs_options(params, parts.check_symmetric),
                ctx.rng,
                ctx.log,
            )
        })
        .transpose()
        .map_err(post_error)?;

    let pip = susie_get_pip::<P>(
        model.alpha.as_ref(),
        Some(&model.v),
        null_column,
        None,
        false,
        params.convergence.prior_tol,
        model.slot.as_ref().map(|slot| &slot.weights[..]),
    )
    .expect("the model has one V per effect");

    // assign_names: the null column is named "null" and has no PIP.
    let mut variable_names = parts.colnames;
    let mut pip_names = variable_names.clone();
    if let (Some(names), Some(null)) = (&mut variable_names, null_column) {
        names[null] = "null".to_string();
        if let Some(kept) = &mut pip_names {
            kept.remove(null);
        }
    }

    let trace = params.track_fit.then(|| {
        snapshots.push(track::snapshot::<P>(&model, niter, lambda_bias));
        track::history(
            snapshots,
            pip_names.as_deref(),
            pip.len(),
            model.alpha.nrow(),
            niter.map(|n| n as i32),
        )
    });

    Ok(SusieFit {
        alpha: model.alpha,
        mu: model.mu,
        mu2: model.mu2,
        v: model.v,
        kl: model.kl,
        lbf: model.lbf,
        lbf_variable: model.lbf_variable,
        sigma2: model.sigma2,
        pi: model.pi,
        null_index: model.null_index,
        fitted_field: (parts.fitted_field)(model.fitted),
        converged: model.converged,
        lbf_grid: (!model.lbf_grid.is_empty()).then(|| {
            model
                .lbf_grid
                .into_iter()
                .map(|g| g.expect("every effect is updated before the fit ends"))
                .collect()
        }),
        slot: model.slot.map(SlotState::into_fit::<P>),
        convergence_reason: model.convergence_reason,
        elbo,
        niter: niter.map(|n| n as i32),
        x_column_scale_factors: Some(parts.scale_factors),
        intercept: parts.intercept,
        fitted: parts.fitted,
        sets,
        pip: Vector {
            data: pip.into(),
            names: pip_names,
        },
        z: None,
        z_is_column: false,
        variable_names,
        trace,
        mismatch: None,
        nig: model.nig.map(|s| NigFit {
            rv: s.rv,
            yy_residual: s.yy_residual,
        }),
        unmappable: match model.unmappable {
            super::ibss::UnmappableState::None => UnmappableFit::None,
            super::ibss::UnmappableState::Inf(s) => UnmappableFit::Inf(s.into_fit()),
            super::ibss::UnmappableState::Ash(s) => UnmappableFit::Ash(s.into_fit()),
        },
        mixture,
        panels: None,
        ser: None,
    })
}

/// `get_intercept.individual` and `get_fitted.individual`: with an intercept,
/// `mean_y - sum(cm * (total / csd))` and the fitted values plus `mean_y`, else 0 and the fitted
/// values as they are. A SuSiE-ash fit then adds `X_theta`.
fn intercept_and_fitted<P: OracleProfile>(
    model: &Model,
    cm: &[f64],
    csd: &[f64],
    mean_y: f64,
    intercept: bool,
) -> (f64, Vec<f64>) {
    let with_theta = |values: Vec<f64>| match model.unmappable.ash() {
        Some(ash) => values
            .iter()
            .zip(&ash.theta_fit)
            .map(|(v, t)| v + t)
            .collect(),
        None => values,
    };
    if !intercept {
        return (0.0, with_theta(model.fitted.clone()));
    }
    let total = total_effect::<P>(model);
    let terms: Vec<f64> = (0..total.len())
        .map(|j| cm[j] * (total[j] / csd[j]))
        .collect();
    let values = model.fitted.iter().map(|v| v + mean_y).collect();
    (mean_y - reduce::sum::<P>(&terms, false), with_theta(values))
}

/// `ibss_finalize` for individual data.
pub(crate) fn ibss_finalize<P: OracleProfile>(
    data: &IndividualData<'_>,
    params: &Params,
    model: Model,
    fitted: Fitted,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let (intercept, values) = intercept_and_fitted::<P>(
        &model,
        &data.x_center.data,
        &data.x_scale.data,
        data.mean_y,
        params.intercept,
    );
    let row_names = match &data.y {
        Response::Vector(v) => v.names.clone(),
        Response::Column(_) => None,
    }
    .or_else(|| data.x.dimnames().and_then(|d| d.rows.clone()));
    let parts = Finish {
        scale_factors: data.x_scale.clone(),
        intercept,
        fitted: Some(Vector {
            data: values.into(),
            names: row_names,
        }),
        corr: params.min_abs_corr.map(|_| match &data.x {
            XMatrix::Dense(m) => CsCorr::X(m.view()),
            XMatrix::Sparse(s) => CsCorr::SparseX(&s.csc),
        }),
        check_symmetric: CsOptions::default().check_symmetric,
        colnames: data.x.colnames().cloned(),
        fitted_field: FittedField::Xr,
    };
    let mut fit = finish::<P>(params, model, fitted, parts, ctx)?;
    if params.compute_univariate_zscore {
        // get_zscore.individual: calc_z on the constructed X and y, without the null column.
        // calc_z's scale() turns a sparse X dense, after a hint, and so does the port.
        let cols = data.x.ncol() - usize::from(params.null_weight.is_some_and(|w| w != 0.0));
        let dense;
        let x = match &data.x {
            XMatrix::Dense(m) => m.view(),
            XMatrix::Sparse(s) => {
                ctx.log.push(messages::sparse_zscore_hint());
                dense = s.csc.dense_cols(&(0..cols).collect::<Vec<_>>());
                dense.as_ref()
            }
        };
        let x = MatRef::new(x.nrow(), cols, &x.data()[..x.nrow() * cols]).expect("n by cols");
        fit.z = Some(Vector::new(calc_z::<P>(
            x,
            data.y.values(),
            params.intercept,
            params.standardize,
            ctx.log,
        )?));
        fit.z_is_column = matches!(data.y, Response::Column(_));
    }
    Ok(fit)
}

/// `ibss_finalize` for a trend-filtering fit: the individual-data methods on a basis that is
/// never formed. Credible-set purity reads `data$X`, which susieR stores as an all-zero sparse
/// matrix, so every pair of variables has correlation 0.
pub(crate) fn ibss_finalize_trend<P: OracleProfile>(
    data: &TrendFilterData,
    params: &Params,
    model: Model,
    fitted: Fitted,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let (intercept, values) = intercept_and_fitted::<P>(
        &model,
        &data.x_center,
        &data.x_scale,
        data.mean_y,
        params.intercept,
    );
    let parts = Finish {
        scale_factors: Vector::new(data.x_scale.clone()),
        intercept,
        fitted: Some(Vector {
            data: values.into(),
            names: data.y.names.clone(),
        }),
        corr: params.min_abs_corr.map(|_| CsCorr::ZeroX {
            nrow: data.y.len(),
            ncol: data.x_scale.len(),
        }),
        check_symmetric: CsOptions::default().check_symmetric,
        colnames: None,
        fitted_field: FittedField::Xr,
    };
    finish::<P>(params, model, fitted, parts, ctx)
}

/// What `get_cs.ss` passes to `susie_get_cs` for purity.
pub(crate) fn ss_cs_corr<'d>(data: &'d SsData<'_>, params: &Params) -> Option<CsCorr<'d>> {
    params.min_abs_corr.or(params.median_abs_corr)?;
    Some(match &data.predictor {
        Predictor::X(x) => CsCorr::X(x.view()),
        // get_cs.ss reads correlations from XtX itself when its diagonal is all 0 or 1.
        Predictor::XtX(xtx) if data.d.data.iter().all(|&d| d == 0.0 || d == 1.0) => {
            CsCorr::Xcorr(xtx.view())
        }
        Predictor::XtX(xtx) => CsCorr::ScaledXtX(xtx.view()),
    })
}

/// `ibss_finalize` for sufficient statistics.
pub(crate) fn ibss_finalize_ss<P: OracleProfile>(
    data: &SsData<'_>,
    params: &Params,
    model: Model,
    fitted: Fitted,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let csd = &data.scale.data;
    // data$y_mean - sum(data$X_colmeans * (total / scale)), where a missing y_mean or column
    // mean makes the result NA.
    let intercept = match (data.y_mean, &data.x_colmeans) {
        (Some(y_mean), ColMeans::Values(cm)) if !y_mean.is_nan() => {
            let total = total_effect::<P>(&model);
            let terms: Vec<f64> = (0..total.len())
                .map(|j| cm.data[j] * (total[j] / csd[j]))
                .collect();
            if terms.iter().any(|t| t.is_nan()) {
                NA_REAL
            } else {
                y_mean - reduce::sum::<P>(&terms, false)
            }
        }
        _ => NA_REAL,
    };
    let parts = Finish {
        scale_factors: data.scale.clone(),
        intercept,
        fitted: None,
        corr: ss_cs_corr(data, params),
        check_symmetric: false,
        colnames: data.predictor.matrix().colnames().cloned(),
        fitted_field: FittedField::XtXr,
    };
    let mut fit = finish::<P>(params, model, fitted, parts, ctx)?;
    // SuSiE-inf's `cleanup_model.ss`.
    if let Some(inf) = fit.unmappable.inf_mut() {
        inf.omega_var = None;
        inf.xt_omega_y = None;
    }
    Ok(fit)
}
