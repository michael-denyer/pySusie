//! SuSiE-ash, `unmappable_effects = "ash"` and `"ash_filter_archived"`: sparse effects plus
//! dense unmappable effects `theta` that `mr.ash` (individual data) or `mr.ash.rss` (sufficient
//! and summary statistics) fits after every sweep, on the residual of the effects it trusts,
//! with `theta` held at 0 where SuSiE is still resolving an effect.
//!
//! Derived from: susieR 4134b03 `R/susie_utils.R` (`init_ash_fields`,
//! `init_ash_fields_filter_archived`, `update_ash_variance_components`,
//! `update_ash_variance_components_filter_archived`, `cleanup_ash_fields`, `get_xcorr`,
//! `compute_ash_masking`, `compute_ash_from_individual_data`, `compute_ash_from_summary_stats`,
//! `run_final_ash_pass`, `get_purity`), `R/individual_data_methods.R` and
//! `R/sufficient_stats_methods.R` (the ash branches of `configure_data`,
//! `initialize_susie_model`, `compute_residuals`, `get_ER2.individual`,
//! `update_variance_components`, `update_derived_quantities` and `get_fitted.individual`),
//! `R/model_methods.R` (`update_model_variance.default`) and `R/susie_workhorse.R`
//! (`susie_workhorse`).
//!
//! Kept as susieR has it: the update runs after every sweep that does not converge, even with a
//! fixed residual variance, and then leaves `sigma2` alone. The final pass after the loop fits
//! the residual of every sparse effect, without the mask, and sets `theta`, `tau2` and `ash_pi`
//! but not `sigma2`. The `"ash"` masking weighs each confident effect by its slot weight and
//! zeroes `theta` under the mask before the fit starts from it; the archived masking does
//! neither. The options `susie.skip_mrash` and `susie.ash_debug` are R options the port does not
//! read, at their defaults. `mr.ash` runs with the sequential update order, so it never draws
//! from Armadillo's generator.
//!
//! Original work: the `AshCache` setup holding the cached correlation matrix and LD
//! neighbourhoods as index lists, which `Ash` borrows or owns.

mod mask;

use std::borrow::Cow;

use mask::{LD_THRESHOLD, MaskStep, Masking};

use super::finalize;
use super::ibss::{DataMethods, Model, Passes};
use super::residual::clamp_sigma2;
use crate::data::messages::{Error, Message, na_condition, stop, unsupported};
use crate::data::params::{Params, Unmappable};
use crate::data::{IndividualData, Predictor, SsData, XMatrix};
use crate::mrash::{self, MrAshOptions, MrAshRssOptions};
use crate::post::PostError;
use crate::post::purity::{safe_cor, safe_cov2cor};
use crate::rmath::blas;
use crate::rmath::cor::median;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, matprod};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `max.iter` of every `mr.ash` and `mr.ash.rss` fit.
const MRASH_MAX_ITER: f64 = 1000.0;
/// The convergence tolerance of the final pass, and of every update after the first.
const CONVTOL: f64 = 1e-4;
/// The looser tolerance of the first update.
const FIRST_CONVTOL: f64 = 1e-3;

/// The model fields SuSiE-ash adds.
#[derive(Clone, Debug, PartialEq)]
pub struct AshState {
    pub tau2: f64,
    /// The unmappable effects on the standardized scale.
    pub theta: Vec<f64>,
    /// `ash_pi`, the mixture weights of the last fit, absent before the first.
    pub pi: Option<Vec<f64>>,
    /// `X_theta` (n values) on individual data, `XtX_theta` (p values) on sufficient statistics.
    pub theta_fit: Vec<f64>,
    /// Whether an update in the loop set `ash_pi`, so that R lists it before
    /// `convergence_reason`. A joint panel fit without `estimate_residual_variance` refits theta
    /// only in the final pass, which adds it after.
    pub pi_from_loop: bool,
    masking: Masking,
}

/// What a SuSiE-ash fit returns beside the sparse fit. R lists `tau2` and `theta` after `pi`,
/// and `ash_pi` after `slot_weights`.
#[derive(Clone, Debug, PartialEq)]
pub struct AshFit {
    pub tau2: f64,
    pub theta: Vec<f64>,
    /// `ash_pi`, absent when no update or final pass fitted `theta`, as after `ibss_finalize`
    /// straight after `ibss_initialize`.
    pub pi: Option<Vec<f64>>,
    /// Whether `ash_pi` precedes `convergence_reason` in R's list.
    pub pi_before_reason: bool,
}

impl AshState {
    pub(crate) fn into_fit(self) -> AshFit {
        AshFit {
            tau2: self.tau2,
            theta: self.theta,
            pi: self.pi,
            pi_before_reason: self.pi_from_loop,
        }
    }
}

/// What `mr.ash` or `mr.ash.rss` fits from, besides the model and the cache.
pub(super) enum Source<'a> {
    /// The centred `y`; the standardized `X` is in the cache.
    Individual { y: &'a [f64] },
    /// `XtX`, `Xty`, `yty` and `n` of the `ss` data.
    Ss {
        xtx: MatRef<'a>,
        xty: &'a [f64],
        yty: f64,
        n: f64,
    },
}

/// Where a fit of the unmappable effects starts: `beta.init` or `mu1_init`, `ash_pi` and the
/// model's `sigma2`.
struct Start<'s> {
    theta: &'s [f64],
    pi: Option<&'s [f64]>,
    sigma2: f64,
    update_sigma: bool,
    convtol: f64,
}

/// What one fit of the unmappable effects returns.
struct AshResult {
    beta: Vec<f64>,
    sigma2: f64,
    pi: Vec<f64>,
    tau2: f64,
}

/// What `configure_data` builds once for SuSiE-ash: the correlation matrix `get_xcorr` caches,
/// its LD neighbourhoods, and on individual data the standardized `X` that
/// `compute_ash_from_individual_data` fits.
#[derive(Clone)]
pub(crate) struct AshCache {
    xcorr: Mat,
    /// For each variable, the variables `j` with `|Xcorr[i, j]| > 0.5` in increasing order, the
    /// rows of `LD_adj`.
    pub(super) neighbours: Vec<Vec<usize>>,
    x_std: Option<Mat>,
}

/// The data of a SuSiE-ash fit: its cache, and what the unmappable effects are fitted from.
pub(crate) struct Ash<'a> {
    pub(super) cache: Cow<'a, AshCache>,
    source: Source<'a>,
    pub(super) archived: bool,
}

/// Set `theta` to 0 on the masked variables.
fn zero_masked(theta: &mut [f64], mask: &[bool]) {
    for (t, &m) in theta.iter_mut().zip(mask) {
        if m {
            *t = 0.0;
        }
    }
}

/// `compute_ash_from_individual_data`: fit `mr.ash` on the standardized design matrix and
/// residual `y - X b`.
fn fit_individual<P: OracleProfile>(
    x_std: MatRef<'_>,
    y: &[f64],
    xb: &[f64],
    start: &Start<'_>,
    log: &mut Vec<Message>,
) -> Result<AshResult, Error> {
    let residuals: Vec<f64> = y.iter().zip(xb).map(|(y, f)| y - f).collect();
    let mut opts = MrAshOptions {
        intercept: false,
        standardize: false,
        sigma2: Some(start.sigma2),
        update_sigma2: start.update_sigma,
        beta_init: Some(start.theta),
        pi: start.pi,
        convtol: start.convtol,
        epstol: 1e-12,
        max_iter: MRASH_MAX_ITER,
        ..MrAshOptions::default()
    };
    let fit = mrash::mr_ash::<P>(x_std, &residuals, &mut opts, log)?;
    let weighted: Vec<f64> = fit
        .data
        .sa2
        .iter()
        .zip(&fit.pi)
        .map(|(s, w)| s * w)
        .collect();
    Ok(AshResult {
        tau2: reduce::sum::<P>(&weighted, false) * fit.sigma2,
        beta: fit.beta,
        sigma2: fit.sigma2,
        pi: fit.pi,
    })
}

/// `compute_ash_from_summary_stats`: fit `mr.ash.rss` from the sufficient-statistics residual
/// `X'y - XtX b`.
#[allow(clippy::too_many_arguments)]
fn fit_ss<P: OracleProfile>(
    xcorr: MatRef<'_>,
    xtx: MatRef<'_>,
    xty: &[f64],
    yty: f64,
    n: f64,
    b: &[f64],
    xb: &[f64],
    start: &Start<'_>,
) -> Result<AshResult, Error> {
    let p = b.len();
    let xtr: Vec<f64> = xty.iter().zip(xb).map(|(y, f)| y - f).collect();
    let bxty: Vec<f64> = b.iter().zip(xty).map(|(b, y)| b * y).collect();
    // as.numeric(t(b) %*% XtX %*% b), from the left.
    let t = blas::threads_for(p * p, blas::max_threads());
    let row = MatRef::new(1, p, b).expect("1 by p");
    let b_xtx = matprod::<P>(Operand::Matrix(row), Operand::Matrix(xtx), t)
        .expect("XtX has one row per variable");
    let quad = matprod::<P>(Operand::Matrix(b_xtx.as_ref()), Operand::Vector(b), t)
        .expect("b has one entry per variable")
        .data()[0];
    let rtr = yty - 2.0 * reduce::sum::<P>(&bxty, false) + quad;
    let d: Vec<f64> = (0..p).map(|j| xtx.get(j, j)).collect();
    let bhat: Vec<f64> = xtr.iter().zip(&d).map(|(x, d)| x / d).collect();
    let shat: Vec<f64> = xtr
        .iter()
        .zip(&d)
        .map(|(x, d)| {
            let v = (rtr - x * x / d) / ((n - 2.0) * d);
            (if 0.0 > v { 0.0 } else { v }).sqrt()
        })
        .collect();
    let var_r = rtr / (n - 1.0);
    // mr.ash's default grid, scaled by the median of the diagonal.
    let med = median::<P>(&d);
    let s0 = mrash::scale_default_sa2_grid(med, n);
    let k = s0.len();
    let uniform = vec![1.0 / k as f64; k];
    let w0 = start.pi.unwrap_or(&uniform);
    let opts = MrAshRssOptions {
        sigma2_e: Some(start.sigma2),
        mu1_init: Some(start.theta),
        tol: start.convtol,
        max_iter: MRASH_MAX_ITER,
        update_w0: true,
        update_sigma: start.update_sigma,
        ..MrAshRssOptions::default()
    };
    let fit = mrash::mr_ash_rss::<P>(&bhat, &shat, xcorr, Some(var_r), n, &s0, w0, &opts)?;
    let weighted: Vec<f64> = s0.iter().zip(&fit.w0).map(|(s, w)| s * w).collect();
    Ok(AshResult {
        tau2: reduce::sum::<P>(&weighted, false) * fit.sigma2_e,
        beta: fit.mu1,
        sigma2: fit.sigma2_e,
        pi: fit.w0,
    })
}

impl AshCache {
    pub(super) fn new(xcorr: Mat, x_std: Option<Mat>) -> AshCache {
        let p = xcorr.ncol();
        let neighbours = (0..p)
            .map(|i| {
                (0..p)
                    .filter(|&j| xcorr.as_ref().get(i, j).abs() > LD_THRESHOLD)
                    .collect()
            })
            .collect();
        AshCache {
            xcorr,
            neighbours,
            x_std,
        }
    }

    /// `configure_data.individual`, which caches `safe_cor(X)`, and the standardized `X`.
    pub(crate) fn individual<P: OracleProfile>(
        data: &IndividualData<'_>,
        log: &mut Vec<Message>,
    ) -> Result<AshCache, Error> {
        let x_std = data
            .standardized_dense()
            .expect("individual_data_constructor refuses a sparse X under unmappable_effects");
        if data.x_d.data.contains(&0.0) {
            return Err(zero_variance());
        }
        let XMatrix::Dense(x) = &data.x else {
            unreachable!("standardized_dense succeeded")
        };
        let xcorr = safe_cor::<P>(x.view(), log).map_err(|e| match e {
            PostError::MissingValue => na_condition(),
            other => stop(other.to_string()),
        })?;
        Ok(AshCache::new(xcorr, Some(x_std)))
    }

    /// `configure_data.ss`, which caches `safe_cov2cor(XtX)`, or `XtX` itself when its diagonal
    /// is all 0 or 1.
    pub(crate) fn sufficient_stats(
        data: &SsData<'_>,
        log: &mut Vec<Message>,
    ) -> Result<AshCache, Error> {
        let Predictor::XtX(xtx) = &data.predictor else {
            return Err(unsupported(
                "unmappable_effects = \"ash\" with a low-rank X in susie_rss (susieR stops by \
                 accident with \"requires numeric/complex matrix/vector arguments\")",
            ));
        };
        // A fractional n reaches mr.ash.rss, which stops with cpp11's message.
        if data.n.value() == 2.0 {
            return Err(unsupported(
                "unmappable_effects = \"ash\" on summary statistics with n = 2, as susie_rss without \
                 n has it (the shat of mr.ash.rss divides by n - 2, and susieR returns a fit of NaN)",
            ));
        }
        if data.d.data.contains(&0.0) {
            return Err(zero_variance());
        }
        let xtx = xtx.view();
        let p = xtx.ncol();
        let unit = (0..p).all(|j| {
            let d = xtx.get(j, j);
            d == 0.0 || d == 1.0
        });
        let xcorr = if unit {
            Mat::from_vec(p, p, xtx.data().to_vec()).expect("p by p")
        } else {
            safe_cov2cor(xtx, log)
        };
        Ok(AshCache::new(xcorr, None))
    }
}

impl<'a> Ash<'a> {
    pub(super) fn new(cache: Cow<'a, AshCache>, source: Source<'a>, archived: bool) -> Ash<'a> {
        Ash {
            cache,
            source,
            archived,
        }
    }

    /// Initial `AshState` for a fit of `l` effects and `p` variables.
    pub(crate) fn initial_state(&self, l: usize, p: usize) -> AshState {
        let fit_len = match self.source {
            Source::Individual { y, .. } => y.len(),
            Source::Ss { .. } => p,
        };
        AshState {
            tau2: 0.0,
            theta: vec![0.0; p],
            pi: None,
            theta_fit: vec![0.0; fit_len],
            pi_from_loop: false,
            masking: Masking::new(l, p),
        }
    }

    pub(super) fn corr(&self, i: usize, j: usize) -> f64 {
        self.cache.xcorr.as_ref().get(i, j).abs()
    }

    /// Fit `mr.ash` or `mr.ash.rss` on the residual `y - X b` and check for NaN outputs.
    fn fit<P: OracleProfile, D: DataMethods>(
        &self,
        methods: &D,
        b: &[f64],
        start: &Start<'_>,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<AshResult, Error> {
        // X b on individual data, XtX b on sufficient statistics.
        passes.computed += 1;
        let xb = methods.reference_multiply::<P>(b);
        let result = match &self.source {
            Source::Individual { y } => {
                let x_std = self.cache.x_std.as_ref();
                let x_std = x_std.expect("AshCache::individual keeps the standardized X");
                fit_individual::<P>(x_std.as_ref(), y, &xb, start, log)?
            }
            Source::Ss { xtx, xty, yty, n } => fit_ss::<P>(
                self.cache.xcorr.as_ref(),
                *xtx,
                xty,
                *yty,
                *n,
                b,
                &xb,
                start,
            )?,
        };
        // A fit that holds NaN, which susieR returns or stops on later.
        let finite = |v: &[f64]| v.iter().all(|x| !x.is_nan());
        if !finite(&result.beta)
            || !finite(&result.pi)
            || result.sigma2.is_nan()
            || result.tau2.is_nan()
        {
            return Err(unsupported(
                "unmappable_effects = \"ash\" where mr.ash or mr.ash.rss returns a fit that holds \
                 NaN",
            ));
        }
        Ok(result)
    }

    /// `update_model_variance.default` on the ash path: the masking step, the fit of the
    /// unmappable effects, then `sigma2` within its bounds when it is estimated, and on
    /// individual data the fitted values of the sparse effects.
    pub(crate) fn update<P: OracleProfile, D: DataMethods>(
        &self,
        methods: &D,
        params: &Params,
        model: &mut Model,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        let state = model
            .unmappable
            .ash_mut()
            .expect("an ash fit has its state");
        let slot_weights = model.slot.as_ref().map(|s| &s.weights[..]);
        let MaskStep { b_confident, mask } = self.mask_step::<P>(
            &mut state.masking,
            model.alpha.as_ref(),
            model.mu.as_ref(),
            slot_weights,
        )?;
        // The "ash" masking zeroes theta under the mask before the fit starts from it.
        if !self.archived {
            zero_masked(&mut state.theta, &mask);
        }
        let convtol = if state.masking.iter < 2 {
            FIRST_CONVTOL
        } else {
            CONVTOL
        };
        let start = Start {
            theta: &state.theta,
            pi: state.pi.as_deref(),
            sigma2: model.sigma2,
            update_sigma: params.estimate_residual_variance,
            convtol,
        };
        let result = self.fit::<P, D>(methods, &b_confident, &start, passes, log)?;
        let mut theta = result.beta;
        zero_masked(&mut theta, &mask);
        passes.computed += 1;
        state.theta_fit = methods.reference_multiply::<P>(&theta);
        state.theta = theta;
        state.tau2 = result.tau2;
        state.pi = Some(result.pi);
        state.pi_from_loop = true;
        if params.estimate_residual_variance {
            model.sigma2 = clamp_sigma2(result.sigma2, params);
        }
        // update_derived_quantities: individual data refits the fitted values of the sparse
        // effects; sufficient statistics keep theirs.
        if matches!(self.source, Source::Individual { .. }) {
            passes.computed += 1;
            model.fitted = methods.reference_multiply::<P>(&finalize::sparse_effect::<P>(model));
        }
        Ok(())
    }

    /// `run_final_ash_pass`: one fit of the unmappable effects on the residual of every sparse
    /// effect, without the mask, which sets `theta`, `tau2` and `ash_pi` and leaves `sigma2`.
    pub(crate) fn final_pass<P: OracleProfile, D: DataMethods>(
        &self,
        methods: &D,
        params: &Params,
        model: &mut Model,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        let b = finalize::sparse_effect::<P>(model);
        let state = model
            .unmappable
            .ash_mut()
            .expect("an ash fit has its state");
        let start = Start {
            theta: &state.theta,
            pi: state.pi.as_deref(),
            sigma2: model.sigma2,
            update_sigma: params.estimate_residual_variance,
            convtol: CONVTOL,
        };
        let result = self.fit::<P, D>(methods, &b, &start, passes, log)?;
        passes.computed += 1;
        state.theta_fit = methods.reference_multiply::<P>(&result.beta);
        state.theta = result.beta;
        state.tau2 = result.tau2;
        state.pi = Some(result.pi);
        Ok(())
    }
}

/// The refusal of a column without variance, which the "ash" fits of susieR cannot take.
fn zero_variance() -> Error {
    unsupported(
        "unmappable_effects = \"ash\" with a column that has no variance, such as a constant \
         column or the null column of null_weight (susie stops by accident with \"missing value \
         where TRUE/FALSE needed\", and susie_ss and susie_rss return a fit of NaN)",
    )
}

/// The ash configuration of individual data, from its cache.
pub(crate) fn individual<'a>(
    data: &'a IndividualData<'a>,
    unmappable: Unmappable,
    cache: Cow<'a, AshCache>,
) -> Ash<'a> {
    let source = Source::Individual { y: data.y.values() };
    Ash::new(cache, source, unmappable == Unmappable::AshFilterArchived)
}

/// The ash configuration of sufficient statistics, from its cache.
pub(crate) fn sufficient_stats<'a>(
    data: &'a SsData<'a>,
    unmappable: Unmappable,
    cache: Cow<'a, AshCache>,
) -> Ash<'a> {
    let Predictor::XtX(xtx) = &data.predictor else {
        unreachable!("AshCache::sufficient_stats refuses a low-rank X")
    };
    let source = Source::Ss {
        xtx: xtx.view(),
        xty: &data.xty.data,
        yty: data.yty,
        n: data.n.value(),
    };
    Ash::new(cache, source, unmappable == Unmappable::AshFilterArchived)
}
