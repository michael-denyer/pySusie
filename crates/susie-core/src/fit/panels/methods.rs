//! The `ss_mixture` data object and its `DataMethods` / `FitData` implementations.
//!
//! Derived from: susieR 4134b03 `R/ss_mixture_methods.R` (every method), `R/rss_mismatch.R`
//! (`get_current_R_finite_B`, `compute_ser_ld_coherence`, `get_R_mismatch_eigen` for
//! `ss_mixture`).

use std::borrow::Cow;

use super::super::elbo::{hadamard, sum_product};
use super::super::finalize::{MixtureFit, SusieFit};
use super::super::ibss::{
    DataMethods, FitContext, Fitted, Model, Passes, SerContext, slot_weighted,
};
use super::super::mismatch::Reference;
use super::super::omega::{
    IterCache, Moments, OmegaCache, effective_b, eloglik_full, eloglik_reduced, mixture_omega, mm,
    optimize_omega, weighted_sum,
};
use super::super::residual::update_model_variance;
use super::super::ser::{self, SerInput, SerOutput};
use super::super::ss_methods::{Ss, check_prior};
use super::super::workhorse::FitData;
use crate::data::messages::{Error, Message, stop};
use crate::data::params::Params;
use crate::data::rss::standardize_x;
use crate::data::{Matrix, RNum, RssData};
use crate::rmath::lapack::{Eigen, eigen_symmetric};
use crate::rmath::mat::Mat;
use crate::rmath::matprod::Operand;
use crate::rmath::ops::{pmax0, symmetrize};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `Rk[id, id]`.
pub(super) fn subset_square(m: &Mat, id: &[usize]) -> Mat {
    let a = m.as_ref();
    let mut out = Vec::with_capacity(id.len() * id.len());
    for &j in id {
        for &i in id {
            out.push(a.get(i, j));
        }
    }
    Mat::from_vec(id.len(), id.len(), out).expect("the kept block")
}

/// `cbind(rbind(Rk, 0), 0)`.
pub(super) fn pad_square(m: &Mat) -> Mat {
    let p = m.nrow();
    let mut out = Vec::with_capacity((p + 1) * (p + 1));
    for j in 0..p {
        out.extend_from_slice(m.as_ref().col(j));
        out.push(0.0);
    }
    out.resize((p + 1) * (p + 1), 0.0);
    Mat::from_vec(p + 1, p + 1, out).expect("p + 1 by p + 1")
}

/// `standardize_X(Xk)` as a [`Mat`], without its names.
pub(super) fn standardized<P: OracleProfile>(x: &Matrix<'_>) -> Mat {
    let (rows, cols, data, _) = standardize_x::<P>(x.clone()).into_parts();
    Mat::from_vec(rows, cols, data.into_owned()).expect("the shape")
}

/// The data object `ss_mixture_constructor` returns, class `c("ss_mixture", "ss")`.
pub(crate) struct MixtureData {
    /// The `ss` fields: `XtX = (n - 1) R_init`, or the factor matrix
    /// `X = form_X_meta(X_list, omega_init) * sqrt(n - 1)`, with `Xty`, `yty`, `n`, `p`, the
    /// finite-reference fields and `eigen_R`.
    pub(super) rss: RssData<'static>,
    /// The correlation matrix of each panel, `safe_cov2cor` of an `R` panel or
    /// `cov2cor(crossprod(standardize_X(X_k)))`, after the `maf` filter and the null column.
    pub(super) panel_r: Vec<Mat>,
    pub(super) omega_init: Vec<f64>,
    /// The reference size of each panel, under `R_finite`.
    pub(super) b_list: Option<Vec<f64>>,
    /// The reduced basis of a short `X` list.
    pub(super) cache: Option<OmegaCache>,
    /// `data$z`.
    pub(super) z: Vec<f64>,
    pub(super) nm1: f64,
    /// `model$predictor_weights`, `rep(n - 1, p)`.
    pub(super) weights: Vec<f64>,
    /// Whether the data has `attr(X, "scaled:scale")`: the factor matrix does, the `XtX` of an
    /// `R` list does not.
    pub(super) has_scale: bool,
}

impl MixtureData {
    fn k(&self) -> usize {
        self.panel_r.len()
    }

    fn p(&self) -> usize {
        self.z.len()
    }

    /// `compute_XtXv_mixture(data, model, v)` at the given weights:
    /// `(n - 1) * Reduce("+", Map(function(w, R) w * (R %*% v), omega, panel_R))`. A panel of
    /// weight 0 is multiplied too, so a value that is not finite reaches the sum.
    fn mixture_product<P: OracleProfile>(&self, omega: &[f64], v: &[f64]) -> Vec<f64> {
        let mut sum: Option<Vec<f64>> = None;
        for (w, r) in omega.iter().zip(&self.panel_r) {
            let rv = mm::<P>(Operand::Matrix(r.as_ref()), Operand::Vector(v));
            let term: Vec<f64> = rv.data().iter().map(|x| w * x).collect();
            sum = Some(match sum {
                None => term,
                Some(s) => s.iter().zip(&term).map(|(a, b)| a + b).collect(),
            });
        }
        sum.expect("at least one panel")
            .iter()
            .map(|x| self.nm1 * x)
            .collect()
    }

    /// `get_R_mismatch_eigen(data, model)` for `ss_mixture`: the spectrum of the current
    /// mixture, from the reduced basis of a short `X` list or from the panels.
    fn mixture_eigen<P: OracleProfile>(&self, omega: &[f64]) -> Result<Eigen, Error> {
        if let Some(cache) = &self.cache {
            return cache.eigen::<P>(omega, self.p());
        }
        let r_mix = symmetrize(weighted_sum(omega, &self.panel_r).as_ref());
        let mut eig = eigen_symmetric(r_mix.as_ref()).map_err(stop)?;
        eig.values = pmax0(&eig.values);
        Ok(eig)
    }

    /// The correlation block `compute_ser_ld_coherence` reads: `omega_k Rk[keep, keep]` summed
    /// over the panels.
    fn coherence_block(&self, omega: &[f64], keep: &[usize]) -> Mat {
        let blocks: Vec<Mat> = self
            .panel_r
            .iter()
            .map(|r| subset_square(r, keep))
            .collect();
        weighted_sum(omega, &blocks)
    }
}

/// What the mixture's methods keep on the model between calls.
struct MixtureState {
    /// `model$omega`, as `optimize_omega` returned it.
    omega: Option<Vec<f64>>,
    converged: bool,
    moments: Option<Moments>,
    /// `model$R_finite_B` once a weight update has set it.
    r_finite_b: Option<f64>,
}

/// The methods of `ss_mixture` data.
pub(crate) struct MixtureSs<'a> {
    data: &'a MixtureData,
    /// `compute_Rv` on the initial reference.
    reference: Ss<'a>,
    state: MixtureState,
}

impl<'a> MixtureSs<'a> {
    fn new(data: &'a MixtureData) -> MixtureSs<'a> {
        MixtureSs {
            data,
            reference: Ss::new(&data.rss.ss),
            state: MixtureState {
                omega: None,
                converged: false,
                moments: None,
                r_finite_b: None,
            },
        }
    }

    /// `get_mixture_omega(data, model)`.
    fn omega<P: OracleProfile>(&self) -> Vec<f64> {
        let raw = self.state.omega.as_deref().unwrap_or(&self.data.omega_init);
        mixture_omega::<P>(raw, self.data.k())
    }

    /// The `ss` data under the panels.
    pub(crate) fn rss(&self) -> &'a RssData<'static> {
        &self.data.rss
    }

    /// `get_current_R_finite_B(data, model)`: `R_finite_B`, which the panel weights move when
    /// each panel has its own size.
    pub(crate) fn r_finite_b(&self) -> f64 {
        self.state.r_finite_b.unwrap_or_else(|| {
            self.data
                .rss
                .r_finite_b
                .expect("the mismatch correction is built only when R_finite_B is set")
        })
    }

    /// The rows and columns `keep` of the mixture's coherence matrix at the current weights.
    pub(crate) fn coherence_block<P: OracleProfile>(&self, keep: &[usize]) -> Mat {
        self.data.coherence_block(&self.omega::<P>(), keep)
    }

    /// The decomposition `get_R_mismatch_eigen` returns at the current weights.
    pub(crate) fn eigen<P: OracleProfile>(&self) -> Result<Option<Cow<'static, Eigen>>, Error> {
        Ok(Some(Cow::Owned(
            self.data.mixture_eigen::<P>(&self.omega::<P>())?,
        )))
    }

    /// The omega M-step of `update_model_variance.ss_mixture`.
    fn update_omega<P: OracleProfile>(&mut self, model: &mut Model) -> Result<(), Error> {
        let data = self.data;
        if data.k() <= 1 || self.state.converged {
            return Ok(());
        }
        let omega_cur = self.omega::<P>();
        let ridge = 1.0 / data.nm1;
        let moments = self
            .state
            .moments
            .clone()
            .expect("an effect update precedes the variance update");
        let sigma2 = model.sigma2;
        let p = data.p();
        let step = match &data.cache {
            Some(cache) => {
                let it = IterCache::new::<P>(cache, &moments);
                optimize_omega::<P>(
                    |w| eloglik_reduced::<P>(cache, w, &it, sigma2, ridge, p),
                    &omega_cur,
                )?
            }
            None => optimize_omega::<P>(
                |w| eloglik_full::<P>(&data.panel_r, w, &data.z, &moments, sigma2, ridge),
                &omega_cur,
            )?,
        };
        self.state.omega = Some(step.omega);
        let omega = self.omega::<P>();
        // model$R_finite_B follows the weights when each panel has its own size.
        if let Some(b_list) = &data.b_list {
            let b = effective_b::<P>(&omega, b_list);
            self.state.r_finite_b = Some(b);
        }
        // XtXr from colSums(alpha * mu), without the slot weights.
        let b_bar = reduce::col_sums::<P>(hadamard(&model.alpha, &model.mu).as_ref(), false);
        model.fitted = data.mixture_product::<P>(&omega, &b_bar);
        if step.converged {
            self.state.converged = true;
        }
        Ok(())
    }
}

impl DataMethods for MixtureSs<'_> {
    type Raw = ();

    /// The weights move once per iteration, so an effect's product is not kept to its next
    /// update.
    const KEEPS_PRODUCTS: bool = false;

    fn n(&self) -> f64 {
        self.data.rss.ss.n.value()
    }

    fn mismatch_ref(&self) -> Option<Reference<'_>> {
        self.data
            .rss
            .r_finite_b
            .is_some()
            .then_some(Reference::Panels(self))
    }

    fn predictor_weights(&self) -> &[f64] {
        &self.data.weights
    }

    fn multiply<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        self.data.mixture_product::<P>(&self.omega::<P>(), b)
    }

    fn reference_multiply<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        self.reference.multiply::<P>(b)
    }

    /// `compute_residuals.ss_mixture`, which has no ash branch: it leaves `theta` out.
    fn residuals<P: OracleProfile>(
        &self,
        fitted_without_l: &[f64],
        _theta_fit: Option<&[f64]>,
    ) -> (Vec<f64>, ()) {
        self.reference.residuals::<P>(fitted_without_l, None)
    }

    fn nig_yy<P: OracleProfile>(&self, at: &SerContext<'_>, raw: &()) -> (f64, bool) {
        self.reference.nig_yy::<P>(at, raw)
    }

    fn kl<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        out: &SerOutput,
        _raw: &(),
        _product: &[f64],
    ) -> (f64, Option<&'static str>) {
        (ser::gaussian_ser_kl::<P>(input, out), None)
    }

    /// `get_ER2.ss_mixture`, at the current weights and without the slot weights.
    fn er2<P: OracleProfile>(
        &self,
        model: &Model,
        _kept: &[Option<Vec<f64>>],
        passes: &mut Passes,
    ) -> f64 {
        let data = self.data;
        let omega = self.omega::<P>();
        let b = hadamard(&model.alpha, &model.mu);
        let betabar = reduce::col_sums::<P>(b.as_ref(), false);
        let postb2 = hadamard(&model.alpha, &model.mu2);
        let xtx_betabar = data.mixture_product::<P>(&omega, &betabar);
        let mut xb2 = 0.0;
        for l in 0..b.nrow() {
            let bl = super::super::ibss::row(&b, l);
            xb2 += sum_product::<P>(&bl, &data.mixture_product::<P>(&omega, &bl));
        }
        passes.computed += 1 + b.nrow();
        data.rss.ss.yty - 2.0 * sum_product::<P>(&betabar, &data.rss.ss.xty.data)
            + sum_product::<P>(&betabar, &xtx_betabar)
            - xb2
            + data.nm1 * reduce::sum::<P>(postb2.data(), false)
    }

    fn validate_prior(
        &self,
        params: &Params,
        model: &Model,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        if params.check_prior != Some(true) {
            return Ok(());
        }
        check_prior(&self.data.rss.ss.xty.data, &self.data.weights, model, log)
    }

    fn ash_updates_when_sigma2_fixed(&self) -> bool {
        false
    }

    fn after_ash_update<P: OracleProfile>(&mut self, model: &mut Model) -> Result<(), Error> {
        self.update_omega::<P>(model)
    }

    /// `update_model_variance.ss_mixture`: `sigma2` by the default chain, then the omega M-step.
    fn update_variance<P: OracleProfile>(
        &mut self,
        params: &Params,
        model: &mut Model,
        er2: f64,
        _log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        model.sigma2 = update_model_variance(params, self.n(), er2, model.sigma2)?;
        self.update_omega::<P>(model)
    }

    /// `update_fitted_values.ss_mixture`: `Z`, `zbar` and `diag_postb2` from the slot weights as
    /// they are before the effect's own moves.
    fn after_effect_update<P: OracleProfile>(&mut self, model: &Model) {
        let nm1 = self.data.nm1;
        let root = nm1.sqrt();
        let mut z = slot_weighted(model, &model.mu);
        for v in z.data_mut() {
            *v *= root;
        }
        let zbar = reduce::col_sums::<P>(z.as_ref(), false);
        let mut b2 = slot_weighted(model, &model.mu2);
        for v in b2.data_mut() {
            *v *= nm1;
        }
        let diag_postb2 = reduce::col_sums::<P>(b2.as_ref(), false);
        self.state.moments = Some(Moments {
            z,
            zbar,
            diag_postb2,
        });
    }

    fn take_mixture(&mut self) -> Option<MixtureFit> {
        let moments = self.state.moments.take()?;
        Some(MixtureFit {
            z: moments.z,
            zbar: moments.zbar,
            diag_postb2: moments.diag_postb2,
            omega: self.state.omega.take(),
            r_finite_b: self.state.r_finite_b,
            omega_converged: self.state.converged,
        })
    }
}

impl FitData for MixtureData {
    type Methods<'m> = MixtureSs<'m>;

    fn methods<P: OracleProfile>(&self) -> MixtureSs<'_> {
        MixtureSs::new(self)
    }

    /// `get_var_y.ss`.
    fn var_y<P: OracleProfile>(&self) -> f64 {
        self.rss.ss.yty / (self.rss.ss.n.value() - 1.0)
    }

    fn p(&self) -> RNum {
        self.rss.ss.p
    }

    fn finalize<P: OracleProfile>(
        &self,
        params: &Params,
        model: Model,
        fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        let mut fit = self.rss.finalize::<P>(params, model, fitted, ctx)?;
        if !self.has_scale {
            // The XtX of an R list has no scaled:scale, so X_column_scale_factors is NULL and
            // the intercept sums no terms.
            fit.x_column_scale_factors = None;
            fit.intercept = self.rss.ss.y_mean.unwrap_or(0.0) - 0.0;
        }
        Ok(fit)
    }
}
