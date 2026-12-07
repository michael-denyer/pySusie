//! The methods of RSS-lambda data: what the IBSS loop asks of the `rss_lambda` class.
//!
//! Derived from: susieR 4134b03 `R/rss_lambda_methods.R` (`initialize_susie_model.rss_lambda`,
//! `initialize_fitted.rss_lambda`, `compute_residuals.rss_lambda`,
//! `compute_ser_statistics.rss_lambda`, `SER_posterior_e_loglik.rss_lambda`,
//! `calculate_posterior_moments.rss_lambda`, `get_ER2.rss_lambda`, `Eloglik.rss_lambda`,
//! `update_fitted_values.rss_lambda`, `update_model_variance.rss_lambda`,
//! `update_variance_components.rss_lambda`, `update_derived_quantities.rss_lambda`,
//! `get_scale_factors.rss_lambda`, `get_intercept.rss_lambda`, `get_cs.rss_lambda`,
//! `get_variable_names.rss_lambda`) and `R/susie_rss_utils.R` (`compute_Dinv`,
//! `precompute_rss_lambda_terms`), outside the multi-panel mixture.
//!
//! Original work: the residual variance optimiser evaluates `Eloglik.rss_lambda` many times on
//! one model. The terms of `get_ER2.rss_lambda` that do not depend on the residual variance are
//! computed once per update; each is the value R recomputes, so the bits are R's.

use std::f64::consts::PI;

use super::{Reference, RssLambdaData};
use crate::data::messages::{Error, Message, na_condition, stop};
use crate::data::params::Params;
use crate::data::robj::{RNum, Vector};
use crate::fit::OPTIMIZE_TOL;
use crate::fit::elbo::sum_product;
use crate::fit::finalize::{self, Finish, FittedField, SusieFit};
use crate::fit::ibss::{
    DataMethods, FitContext, Fitted, Model, Passes, SerContext, slot_weighted_by,
};
use crate::fit::prior::{MissingValue, PriorMethod};
use crate::fit::residual::clamp_sigma2;
use crate::fit::ser::{SerInput, SerOutput, SerStats, ser_from_stats_or_mixture};
use crate::fit::workhorse::FitData;
use crate::post::cs::CsCorr;
use crate::rmath::blas;
use crate::rmath::brent::optimize;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, crossprod, matprod};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `model$SinvRj` and `model$RjSinvRj`, which change only when the residual variance does.
struct Derived {
    sinv_rj: Mat,
    rj_sinv_rj: Vec<f64>,
}

/// The `rss_lambda` data object with what its methods read on every call.
pub(crate) struct RssLambda<'a> {
    data: &'a RssLambdaData<'a>,
    threads: usize,
    derived: Derived,
    /// Snapshot of `model.slot.weights` captured in `after_effect_update`, before `update_c_hat`
    /// moves the last effect's weight.
    weights_at_update: Option<Vec<f64>>,
}

/// `compute_Dinv(model, data)`: `1 / (sigma2 * D + lambda)`, with an infinite value set to 0.
fn dinv(data: &RssLambdaData<'_>, sigma2: f64) -> Vec<f64> {
    data.eigen
        .values
        .iter()
        .map(|&d| {
            let v = 1.0 / (sigma2 * d + data.lambda);
            if v.is_infinite() { 0.0 } else { v }
        })
        .collect()
}

/// `update_derived_quantities.rss_lambda`: `SinvRj <- V %*% (Dinv * D * Vt)` and
/// `RjSinvRj <- colSums(Vt * (Dinv * D^2 * Vt))`.
fn derive<P: OracleProfile>(data: &RssLambdaData<'_>, threads: usize, sigma2: f64) -> Derived {
    let p = data.z.len();
    let d = &data.eigen.values;
    let dinv = dinv(data, sigma2);
    let v = data.eigen.vectors.as_ref();
    let w1: Vec<f64> = (0..p).map(|k| dinv[k] * d[k]).collect();
    let w2: Vec<f64> = (0..p).map(|k| dinv[k] * (d[k] * d[k])).collect();
    // Vt[k, j] is V[j, k], and a vector recycles down the rows of Vt.
    let mut scaled = vec![0.0; p * p];
    let mut squares = vec![0.0; p * p];
    for j in 0..p {
        for k in 0..p {
            let vt = v.get(j, k);
            scaled[k + j * p] = w1[k] * vt;
            squares[k + j * p] = vt * (w2[k] * vt);
        }
    }
    let sinv_rj = matprod::<P>(
        Operand::Matrix(v),
        Operand::Matrix(MatRef::new(p, p, &scaled).expect("p by p")),
        threads,
    )
    .expect("both p by p");
    let rj_sinv_rj = reduce::col_sums::<P>(MatRef::new(p, p, &squares).expect("p by p"), false);
    Derived {
        sinv_rj,
        rj_sinv_rj,
    }
}

impl<'a> RssLambda<'a> {
    pub(crate) fn new<P: OracleProfile>(data: &'a RssLambdaData<'a>) -> RssLambda<'a> {
        let p = data.z.len();
        let threads = blas::threads_for(p * p, blas::max_threads());
        // initialize_susie_model.rss_lambda computes these from params$residual_variance.
        let derived = derive::<P>(data, threads, data.residual_variance);
        RssLambda {
            data,
            threads,
            derived,
            weights_at_update: None,
        }
    }

    fn v(&self) -> MatRef<'_> {
        self.data.eigen.vectors.as_ref()
    }

    /// The terms of `get_ER2.rss_lambda` that do not depend on the residual variance.
    fn er2_terms<P: OracleProfile>(&self, model: &Model) -> Er2Terms {
        let p = self.data.z.len();
        let v = self.v();
        // precompute_rss_lambda_terms: Z <- sw * alpha * mu and colSums(sw * alpha * mu2). R
        // caches them in update_fitted_values, so the last effect updated still has the slot
        // weight it had before update_c_hat moved it.
        let sw = self
            .weights_at_update
            .as_deref()
            .or_else(|| model.slot.as_ref().map(|slot| &slot.weights[..]));
        let z = slot_weighted_by(sw, model, &model.mu);
        let zbar = reduce::col_sums::<P>(z.as_ref(), false);
        let postb2 = reduce::col_sums::<P>(slot_weighted_by(sw, model, &model.mu2).as_ref(), false);
        let vtzbar = crossprod::<P>(Operand::Matrix(v), Operand::Vector(&zbar), self.threads)
            .expect("one mean per variable");
        let vtzbar2: Vec<f64> = vtzbar.data().iter().map(|x| x * x).collect();
        let mut vtz_rows = matprod::<P>(
            Operand::Matrix(z.as_ref()),
            Operand::Matrix(v),
            self.threads,
        )
        .expect("one column per variable");
        for x in vtz_rows.data_mut() {
            *x *= *x;
        }
        let v2: Vec<f64> = v.data().iter().map(|x| x * x).collect();
        Er2Terms {
            zbar,
            postb2,
            vtzbar2,
            vtz_rows2: vtz_rows,
            v2: Mat::from_vec(p, p, v2).expect("p by p"),
        }
    }

    /// `get_ER2.rss_lambda(data, model)` at residual variance `sigma2`.
    fn er2_at<P: OracleProfile>(&self, terms: &Er2Terms, sigma2: f64) -> f64 {
        let data = self.data;
        let p = data.z.len();
        let d = &data.eigen.values;
        let dinv = dinv(data, sigma2);
        let vtz = &data.vtz;

        let weighted: Vec<f64> = (0..p).map(|k| (dinv[k] * vtz[k]) * vtz[k]).collect();
        let mut z_sinv_z = reduce::sum::<P>(&weighted, false);
        if data.lambda > 0.0 {
            z_sinv_z += data.z_null_norm2 / data.lambda;
        }

        let inner: Vec<f64> = (0..p).map(|k| dinv[k] * (d[k] * vtz[k])).collect();
        let tmp = matprod::<P>(
            Operand::Matrix(self.v()),
            Operand::Matrix(MatRef::new(p, 1, &inner).expect("p by 1")),
            self.threads,
        )
        .expect("p by p times p by 1");
        let term2 = -2.0 * sum_product::<P>(tmp.data(), &terms.zbar);

        let w2: Vec<f64> = (0..p).map(|k| dinv[k] * (d[k] * d[k])).collect();
        let term3 = sum_product::<P>(&terms.vtzbar2, &w2);

        let per_effect = matprod::<P>(
            Operand::Matrix(terms.vtz_rows2.as_ref()),
            Operand::Vector(&w2),
            self.threads,
        )
        .expect("one weight per eigenvalue");
        let term4 = reduce::sum::<P>(per_effect.data(), false);

        // rowSums((V^2) * rep(Dinv * D^2, each = nrow(V))).
        let mut scaled = terms.v2.clone();
        for (column, &w) in scaled.data_mut().chunks_exact_mut(p).zip(&w2) {
            for x in column {
                *x *= w;
            }
        }
        let diag_rsinvr = reduce::row_sums::<P>(scaled.as_ref(), false);
        let term5 = sum_product::<P>(&diag_rsinvr, &terms.postb2);

        z_sinv_z + term2 + term3 - term4 + term5
    }

    /// `Eloglik.rss_lambda(data, model)` at residual variance `sigma2`, from `get_ER2`'s value.
    fn eloglik_at<P: OracleProfile>(&self, sigma2: f64, er2: f64) -> f64 {
        let logs: Vec<f64> = self
            .data
            .eigen
            .values
            .iter()
            .map(|&d| sigma2 * d + self.data.lambda)
            .filter(|&d| d > 0.0)
            .map(f64::ln)
            .collect();
        -(logs.len() as f64 / 2.0) * (2.0 * PI).ln()
            - 0.5 * reduce::sum::<P>(&logs, false)
            - 0.5 * er2
    }
}

struct Er2Terms {
    /// `model$zbar`, `colSums(alpha * mu)`.
    zbar: Vec<f64>,
    /// `model$diag_postb2`, `colSums(alpha * mu2)`.
    postb2: Vec<f64>,
    /// `crossprod(V, zbar)^2`.
    vtzbar2: Vec<f64>,
    /// `(model$Z %*% V)^2`, L by p.
    vtz_rows2: Mat,
    /// `V^2`.
    v2: Mat,
}

impl DataMethods for RssLambda<'_> {
    type Raw = ();

    /// `compute_residuals` and `update_fitted_values` multiply the same `alpha[l, ] * mu[l, ]`.
    const KEEPS_PRODUCTS: bool = true;

    fn n(&self) -> f64 {
        self.data.n.map_or(f64::NAN, RNum::value)
    }

    fn predictor_weights(&self) -> &[f64] {
        &[]
    }

    fn after_effect_update<P: OracleProfile>(&mut self, model: &Model) {
        if let Some(slot) = model.slot.as_ref() {
            match &mut self.weights_at_update {
                Some(buf) => buf.clone_from(&slot.weights),
                None => self.weights_at_update = Some(slot.weights.clone()),
            }
        }
    }

    /// `compute_Rv(data, v)`: `as.vector(R %*% v)`, or `as.vector(crossprod(X, X %*% v))` with
    /// the factor matrix.
    fn multiply<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        let v = Operand::Vector(b);
        match &self.data.reference {
            Reference::R(r) => matprod::<P>(Operand::Matrix(r.view()), v, self.threads),
            Reference::X(x) => {
                let x = Operand::Matrix(x.as_ref());
                let xv = matprod::<P>(x, v, self.threads).expect("one coefficient per variable");
                crossprod::<P>(x, Operand::Matrix(xv.as_ref()), self.threads)
            }
        }
        .expect("one coefficient per variable")
        .into_vec()
    }

    fn residuals<P: OracleProfile>(
        &self,
        fitted_without_l: &[f64],
        _theta_fit: Option<&[f64]>,
    ) -> (Vec<f64>, ()) {
        let residuals = self
            .data
            .z
            .data
            .iter()
            .zip(fitted_without_l)
            .map(|(z, f)| z - f)
            .collect();
        (residuals, ())
    }

    fn ser<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        v_init: f64,
        method: PriorMethod,
        check_null_threshold: f64,
        at: &SerContext<'_>,
    ) -> Result<SerOutput, MissingValue> {
        debug_assert!(
            input.inflation.is_none(),
            "susie_rss_lambda has no R_finite"
        );
        // signal <- as.vector(crossprod(model$SinvRj, model$residuals)).
        let signal = crossprod::<P>(
            Operand::Matrix(self.derived.sinv_rj.as_ref()),
            Operand::Vector(input.residuals),
            self.threads,
        )
        .expect("one residual per variable");
        let shat2: Vec<f64> = self.derived.rj_sinv_rj.iter().map(|v| 1.0 / v).collect();
        let betahat: Vec<f64> = signal
            .data()
            .iter()
            .zip(&shat2)
            .map(|(s, v)| s * v)
            .collect();
        // calculate_posterior_moments.rss_lambda forms the same betahat.
        let stats = SerStats {
            moments_betahat: betahat.clone(),
            betahat,
            shat2,
        };
        ser_from_stats_or_mixture::<P>(
            &stats,
            input.log_prior_weights,
            v_init,
            method,
            check_null_threshold,
            at.mixture,
        )
    }

    /// `compute_kl.default` with `SER_posterior_e_loglik.rss_lambda`.
    fn kl<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        out: &SerOutput,
        _raw: &(),
        _product: &[f64],
    ) -> (f64, Option<&'static str>) {
        let p = out.alpha.len();
        let eb: Vec<f64> = out.alpha.iter().zip(&out.mu).map(|(a, m)| a * m).collect();
        let eb2: Vec<f64> = out.alpha.iter().zip(&out.mu2).map(|(a, m)| a * m).collect();
        let dinv = dinv(self.data, input.residual_variance);
        let r_resid = self.multiply::<P>(input.residuals);
        let vt_eb = crossprod::<P>(
            Operand::Matrix(self.v()),
            Operand::Vector(&eb),
            self.threads,
        )
        .expect("one mean per variable");
        let scaled: Vec<f64> = dinv.iter().zip(vt_eb.data()).map(|(d, v)| d * v).collect();
        let sinv_eb = matprod::<P>(
            Operand::Matrix(self.v()),
            Operand::Matrix(MatRef::new(p, 1, &scaled).expect("p by 1")),
            self.threads,
        )
        .expect("p by p times p by 1");
        let e_loglik = -0.5
            * (-2.0 * sum_product::<P>(&r_resid, sinv_eb.data())
                + sum_product::<P>(&self.derived.rj_sinv_rj, &eb2));
        (-out.lbf_model + e_loglik, None)
    }

    fn er2<P: OracleProfile>(
        &self,
        model: &Model,
        _kept: &[Option<Vec<f64>>],
        passes: &mut Passes,
    ) -> f64 {
        passes.computed += 1;
        self.er2_at::<P>(&self.er2_terms::<P>(model), model.sigma2)
    }

    fn eloglik<P: OracleProfile>(&self, model: &Model, er2: f64) -> f64 {
        self.eloglik_at::<P>(model.sigma2, er2)
    }

    /// `update_model_variance.rss_lambda`: the maximum-likelihood residual variance on
    /// `[1e-4, 1 - lambda]`, clamped to its bounds, then the quantities derived from it.
    fn update_variance<P: OracleProfile>(
        &mut self,
        params: &Params,
        model: &mut Model,
        _er2: f64,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        if !params.estimate_residual_variance {
            return Ok(());
        }
        let upper_bound = 1.0 - self.data.lambda;
        let terms = self.er2_terms::<P>(model);
        let objective =
            |sigma2: f64| self.eloglik_at::<P>(sigma2, self.er2_at::<P>(&terms, sigma2));
        let opt = optimize::<P>(objective, 1e-4, upper_bound, OPTIMIZE_TOL, true)
            .map_err(|e| stop(e.to_string()))?;
        log.extend(opt.warnings.iter().copied().map(Message::r_warning));
        let mut estimate = opt.argmin;
        let (at_estimate, at_upper) = (objective(estimate), objective(upper_bound));
        if at_estimate.is_nan() || at_upper.is_nan() {
            return Err(na_condition());
        }
        if at_estimate < at_upper {
            estimate = upper_bound;
        }
        model.sigma2 = clamp_sigma2(estimate, params);
        self.derived = derive::<P>(self.data, self.threads, model.sigma2);
        Ok(())
    }
}

impl FitData for RssLambdaData<'_> {
    type Methods<'a>
        = RssLambda<'a>
    where
        Self: 'a;

    fn methods<P: OracleProfile>(&self) -> RssLambda<'_> {
        RssLambda::new::<P>(self)
    }

    /// `get_var_y.rss_lambda`.
    fn var_y<P: OracleProfile>(&self) -> f64 {
        1.0
    }

    fn p(&self) -> RNum {
        self.p
    }

    /// `ibss_finalize` for RSS-lambda data: unit scale factors, the given intercept, and credible
    /// sets whose purity reads `safe_cov2cor(data$R)`, or `data$X` with the factor matrix.
    fn finalize<P: OracleProfile>(
        &self,
        params: &Params,
        model: Model,
        fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        let p = self.z.len();
        let parts = Finish {
            scale_factors: Vector::new(vec![1.0; p]),
            intercept: self.intercept_value,
            fitted: None,
            corr: params.min_abs_corr.map(|_| match &self.reference {
                Reference::R(r) => CsCorr::Cov2cor(r.view()),
                Reference::X(x) => CsCorr::X(x.as_ref()),
            }),
            check_symmetric: false,
            colnames: self.z.names.clone(),
            fitted_field: |_| FittedField::None,
        };
        finalize::finish::<P>(params, model, fitted, parts, ctx)
    }
}
