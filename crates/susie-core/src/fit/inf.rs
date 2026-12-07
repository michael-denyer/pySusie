//! SuSiE-inf, `unmappable_effects = "inf"`: sparse effects plus an infinitesimal effect of
//! variance `tau2` on every variable, fitted in the eigenspace of the standardized `X'X`, for
//! `susie`, `susie_ss` and `susie_rss`.
//!
//! Derived from: susieR 4134b03 `R/susie_utils.R` (`compute_eigen_decomposition`,
//! `add_eigen_decomposition`, `scale_design_matrix`, `compute_omega_quantities`,
//! `compute_theta_blup`, `mom_unmappable`, `compute_elbo_inf`),
//! `R/individual_data_methods.R` and `R/sufficient_stats_methods.R` (the `inf` branches of
//! `configure_data`, `initialize_susie_model`, `compute_residuals`, `compute_ser_statistics`,
//! `SER_posterior_e_loglik`, `neg_loglik`, `update_fitted_values`,
//! `update_variance_components`, `update_derived_quantities`, `cleanup_model.ss`),
//! `R/single_effect_regression.R` (`single_effect_update`, and
//! `optimize_scalar_prior_variance` on the linear scale),
//! `R/model_methods.R` (`get_objective.default`, `update_model_variance.default`) and
//! `R/generic_methods.R` (`get_total_effect`).
//!
//! Kept as susieR has it: `compute_residuals` and `update_fitted_values` weigh each effect by
//! its slot weight, but `compute_theta_blup`, `mom_unmappable` and `compute_elbo_inf` sum the
//! effects without it (`R/susie_utils.R:1219`, `:1297`, `:2523`). The initial omega quantities
//! use `var(y)` as the residual variance, even when `residual_variance` gives another start.
//!
//! Original work: the `Eigen` setup state, which holds the eigen decomposition that
//! `configure_data` attaches for the inf path.

use super::SQRT_DBL_EPSILON;
use super::design::Design;
use super::elbo;
use super::finalize;
use super::ibss::{DataMethods, Mode, Model, Passes, SerPrior, UnmappableState};
use super::mismatch::Mismatch;
use super::mixture::{self, Mixture};
use super::prior::{MissingValue, PriorMethod, apply_null_check, r_if};
use super::residual::clamp_sigma2;
use super::ser::{self, SerInput, SerOutput, SerStats};
use super::workhorse::UnmappableSetup;
use crate::data::messages::{Error, Message, na_condition, stop, unsupported};
use crate::data::params::Params;
use crate::data::{IndividualData, Predictor, SsData};
use crate::post::cs::order_decreasing;
use crate::rmath::blas;
use crate::rmath::brent::optim_brent;
use crate::rmath::lapack::eigen_symmetric;
use crate::rmath::lapack::svd;
use crate::rmath::lapack::{DEFAULT_TOL, solve};
use crate::rmath::lapack::{RANK_DEFICIENT, chol_pivot};
use crate::rmath::logsumexp::log_sum_exp;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{self, Operand};
use crate::rmath::ops::pmax0;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// The bounds of the linear-scale search for V, `optim_bounds` in `compute_ser_statistics`.
const V_BOUNDS: (f64, f64) = (0.0, 1.0);

/// What `add_eigen_decomposition` adds to the data object, and the sufficient statistics the
/// `inf` methods read from it.
#[derive(Clone, Debug)]
pub(crate) struct Eigen {
    /// `data$eigen_vectors`, p by r.
    pub v: Mat,
    /// `data$eigen_vectors_sq`, `V^2`.
    pub v_sq: Mat,
    /// `data$eigen_values`, the r squared singular values.
    pub d2: Vec<f64>,
    /// `data$VtXty`.
    pub vt_xty: Vec<f64>,
    /// `data$Xty`.
    pub xty: Vec<f64>,
    /// `data$yty`.
    pub yty: f64,
    /// `data$n`.
    pub n: f64,
    /// Whether `XtOmegay` is a p by 1 matrix, as `t(V) %*% Xty` makes it on the ss path, so that
    /// `theta` becomes one after the first moment update.
    pub column: bool,
}

/// The model fields SuSiE-inf adds.
#[derive(Clone, Debug, PartialEq)]
pub struct InfState {
    /// `model$omega_var`: `tau2 * D^2 + sigma2`, one per eigenvalue.
    pub omega_var: Vec<f64>,
    /// `model$XtOmegay`.
    pub xt_omega_y: Vec<f64>,
    /// `model$predictor_weights`, the diagonal of `X' Omega^-1 X`.
    pub predictor_weights: Vec<f64>,
    pub tau2: f64,
    pub theta: Vec<f64>,
    /// Whether R holds `theta` as a p by 1 matrix.
    pub theta_is_column: bool,
}

/// What a SuSiE-inf fit returns beside the sparse fit: `tau2` and `theta`, and on individual
/// data also `omega_var` and `XtOmegay`, which `cleanup_model.ss` removes from the others.
#[derive(Clone, Debug, PartialEq)]
pub struct InfFit {
    pub omega_var: Option<Vec<f64>>,
    pub xt_omega_y: Option<Vec<f64>>,
    pub tau2: f64,
    pub theta: Vec<f64>,
    /// Whether R returns `theta` as a p by 1 matrix: on the ss path after a moment update.
    pub theta_is_column: bool,
}

impl InfState {
    pub(crate) fn into_fit(self, keeps_omega: bool) -> InfFit {
        InfFit {
            omega_var: keeps_omega.then_some(self.omega_var),
            xt_omega_y: keeps_omega.then_some(self.xt_omega_y),
            tau2: self.tau2,
            theta: self.theta,
            theta_is_column: self.theta_is_column,
        }
    }
}

fn threads(work: usize) -> usize {
    blas::threads_for(work, blas::max_threads())
}

fn mat_vec<P: OracleProfile>(x: &Mat, v: &[f64]) -> Vec<f64> {
    let t = threads(x.data().len());
    matprod::matprod::<P>(Operand::Matrix(x.as_ref()), Operand::Vector(v), t)
        .expect("the eigen factors conform")
        .into_vec()
}

/// `crossprod(V, v)`.
fn cross_vec<P: OracleProfile>(x: &Mat, v: &[f64]) -> Vec<f64> {
    let t = threads(x.data().len());
    matprod::crossprod::<P>(Operand::Matrix(x.as_ref()), Operand::Vector(v), t)
        .expect("the eigen factors conform")
        .into_vec()
}

/// `t(V) %*% v`, which takes `%*%`'s route on the transposed matrix, not `crossprod`'s.
fn t_mat_vec<P: OracleProfile>(vt: &Mat, v: &[f64]) -> Vec<f64> {
    mat_vec::<P>(vt, v)
}

fn squares(m: &Mat) -> Mat {
    let data = m.data().iter().map(|v| v * v).collect();
    Mat::from_vec(m.nrow(), m.ncol(), data).expect("the shape is kept")
}

impl Eigen {
    /// `add_eigen_decomposition` on individual data: the full thin SVD of the standardized `X`,
    /// `X'y`, `y'y` and `V' X'y = d * U'y`.
    pub(crate) fn of_individual<P: OracleProfile>(
        data: &IndividualData<'_>,
    ) -> Result<Eigen, Error> {
        // individual_data_constructor refuses this already; data built another way stops here.
        let x_std = data.standardized_dense().ok_or_else(|| {
            unsupported("unmappable_effects with a sparse X, which susieR densifies")
        })?;
        let (n, p) = (x_std.nrow(), x_std.ncol());
        let np = n.min(p);
        let sv = svd(x_std.as_ref(), np, np).map_err(stop)?;
        drop(x_std);
        let u = sv.u.expect("nu > 0");
        let v = sv.v.expect("nv > 0");
        let y = data.y.values();
        let uty = cross_vec::<P>(&u, y);
        let vt_xty = sv.d.iter().zip(&uty).map(|(d, u)| d * u).collect();
        let xty = Design::new(data).xty::<P>(y);
        let y2: Vec<f64> = y.iter().map(|v| v * v).collect();
        Ok(Eigen {
            v_sq: squares(&v),
            d2: sv.d.iter().map(|d| d * d).collect(),
            v,
            vt_xty,
            xty,
            yty: reduce::sum::<P>(&y2, false),
            n: data.n.value(),
            column: false,
        })
    }

    /// `add_eigen_decomposition` on sufficient statistics: `compute_eigen_decomposition(XtX, n)`,
    /// a pivoted Cholesky and the SVD of its factor when `n + 1 < p`, else `eigen(XtX / n)`.
    pub(crate) fn of_ss<P: OracleProfile>(
        data: &SsData<'_>,
        log: &mut Vec<Message>,
    ) -> Result<Eigen, Error> {
        let Predictor::XtX(xtx) = &data.predictor else {
            return Err(unsupported(
                "unmappable_effects = \"inf\" with a low-rank X in susie_rss (susieR stops by \
                 accident with \"requires numeric/complex matrix/vector arguments\")",
            ));
        };
        let xtx = xtx.view();
        let p = xtx.ncol();
        let n = data.n.value();
        let mut decomposed = None;
        if n.is_finite() && n + 1.0 < p as f64 {
            let ch = chol_pivot(xtx, -1.0).map_err(stop)?;
            if ch.warned {
                log.push(Message::r_warning(RANK_DEFICIENT));
            }
            let r = ch.rank;
            if r >= 1 {
                // ch[seq_len(r), order(piv)]: column k is the column whose pivot is k.
                let mut inverse = vec![0; p];
                for (m, &k) in ch.pivot.iter().enumerate() {
                    inverse[k as usize - 1] = m;
                }
                let chr = ch.r.as_ref();
                // L = t(B), p by r: L[k, i] = ch[i, inverse[k]].
                let mut l = Vec::with_capacity(p * r);
                for i in 0..r {
                    l.extend(inverse.iter().map(|&m| chr.get(i, m)));
                }
                let l = MatRef::new(p, r, &l).expect("p by r");
                let sv = svd(l, p.min(r), 0).map_err(stop)?;
                decomposed = Some((
                    sv.u.expect("nu > 0"),
                    pmax0(&sv.d.iter().map(|d| d * d).collect::<Vec<f64>>()),
                ));
            }
        }
        let (v, d2) = match decomposed {
            Some(found) => found,
            None if p == 1 => {
                // eig$vectors[, idx] drops to a vector, and sweep() then stops.
                return Err(unsupported(
                    "unmappable_effects = \"inf\" with one variable in susie_ss or susie_rss \
                     (susieR stops by accident with \"'dims' cannot be of length 0\")",
                ));
            }
            None => {
                let ld: Vec<f64> = xtx.data().iter().map(|v| v / n).collect();
                let eig = eigen_symmetric(MatRef::new(p, p, &ld).expect("p by p")).map_err(stop)?;
                let idx = order_decreasing(&eig.values);
                let vectors = eig.vectors;
                (
                    vectors.columns(&idx),
                    pmax0(&idx.iter().map(|&k| eig.values[k] * n).collect::<Vec<f64>>()),
                )
            }
        };
        // t(V) %*% Xty.
        let vt_xty = t_mat_vec::<P>(&v.transpose(), &data.xty.data);
        Ok(Eigen {
            v_sq: squares(&v),
            v,
            d2,
            vt_xty,
            xty: data.xty.data.to_vec(),
            yty: data.yty,
            n,
            column: true,
        })
    }

    /// `compute_omega_quantities(data, tau2, sigma2)`: `omega_var` and the diagonal of
    /// `X' Omega^-1 X`, `rowSums(sweep(V^2, 2, D^2 / omega_var, "*"))`.
    fn omega<P: OracleProfile>(&self, tau2: f64, sigma2: f64) -> (Vec<f64>, Vec<f64>) {
        let omega_var: Vec<f64> = self.d2.iter().map(|d| tau2 * d + sigma2).collect();
        let w: Vec<f64> = self.d2.iter().zip(&omega_var).map(|(d, o)| d / o).collect();
        let (p, r) = (self.v_sq.nrow(), self.v_sq.ncol());
        let mut swept = self.v_sq.data().to_vec();
        for (k, column) in swept.chunks_exact_mut(p.max(1)).enumerate().take(r) {
            for v in column {
                *v *= w[k];
            }
        }
        let diag = reduce::row_sums::<P>(MatRef::new(p, r, &swept).expect("p by r"), false);
        (omega_var, diag)
    }

    /// The omega caches `initialize_susie_model` and `update_derived_quantities` leave:
    /// `omega_var`, `predictor_weights` and `XtOmegay = V %*% (VtXty / omega_var)`.
    pub(crate) fn state<P: OracleProfile>(
        &self,
        tau2: f64,
        sigma2: f64,
        theta: Vec<f64>,
        theta_is_column: bool,
    ) -> InfState {
        let (omega_var, predictor_weights) = self.omega::<P>(tau2, sigma2);
        let scaled: Vec<f64> = self
            .vt_xty
            .iter()
            .zip(&omega_var)
            .map(|(x, o)| x / o)
            .collect();
        InfState {
            xt_omega_y: mat_vec::<P>(&self.v, &scaled),
            omega_var,
            predictor_weights,
            tau2,
            theta,
            theta_is_column,
        }
    }

    /// `V %*% ((Vtb * D^2) / omega_var)`, the part of `X' Omega^-1 X b` the residuals subtract.
    fn omega_product<P: OracleProfile>(&self, vtb: &[f64], omega_var: &[f64]) -> Vec<f64> {
        let w: Vec<f64> = (0..vtb.len())
            .map(|k| vtb[k] * self.d2[k] / omega_var[k])
            .collect();
        mat_vec::<P>(&self.v, &w)
    }
}

/// `colSums(mu * alpha)`, the effects without their slot weights.
fn unweighted_total<P: OracleProfile>(model: &Model) -> Vec<f64> {
    let products = elbo::hadamard(&model.mu, &model.alpha);
    reduce::col_sums::<P>(products.as_ref(), false)
}

/// The sums of the variational second moments that `mom_unmappable` and `compute_elbo_inf`
/// share: `Vtb`, from `vtb_of(b)`, and `diag(V' M V)`.
fn second_moments<P: OracleProfile>(
    eigen: &Eigen,
    model: &Model,
    omega: &dyn Fn(usize, usize) -> f64,
    vtb_of: &dyn Fn(&[f64]) -> Vec<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let (l_count, p) = (model.alpha.nrow(), model.alpha.ncol());
    let b = unweighted_total::<P>(model);
    let vtb = vtb_of(&b);
    let mut diag: Vec<f64> = vtb.iter().map(|v| v * v).collect();
    let mut tmp_d = vec![0.0; p];
    let (alpha, mu) = (model.alpha.as_ref(), model.mu.as_ref());
    for l in 0..l_count {
        let bl: Vec<f64> = (0..p).map(|j| mu.get(l, j) * alpha.get(l, j)).collect();
        let vtbl = vtb_of(&bl);
        for (d, v) in diag.iter_mut().zip(&vtbl) {
            *d -= v * v;
        }
        for (j, t) in tmp_d.iter_mut().enumerate() {
            let m = mu.get(l, j);
            *t += alpha.get(l, j) * (m * m + 1.0 / omega(l, j));
        }
    }
    // rowSums(sweep(t(V^2), 2, tmpD, "*")): row k sums V[j, k]^2 * tmpD[j] over j.
    let (pv, r) = (eigen.v_sq.nrow(), eigen.v_sq.ncol());
    let vsq = eigen.v_sq.as_ref();
    let mut swept = Vec::with_capacity(r * pv);
    for (j, &t) in tmp_d.iter().enumerate().take(pv) {
        swept.extend((0..r).map(|k| vsq.get(j, k) * t));
    }
    let sums = reduce::row_sums::<P>(MatRef::new(r, pv, &swept).expect("r by p"), false);
    for (d, s) in diag.iter_mut().zip(&sums) {
        *d += s;
    }
    (vtb, diag)
}

/// `omega[l, j] = predictor_weights[j] + 1 / V[l]`.
fn omega_matrix<'a>(pw: &'a [f64], v: &'a [f64]) -> impl Fn(usize, usize) -> f64 + 'a {
    move |l, j| pw[j] + 1.0 / v[l]
}

/// `compute_elbo_inf(...)` at the model's `tau2` and `sigma2`, with omega recomputed for them.
fn objective<P: OracleProfile>(eigen: &Eigen, model: &Model, vt: &Mat) -> f64 {
    let state = model.unmappable.inf().expect("an inf fit has its state");
    let (tau2, sigma2) = (state.tau2, model.sigma2);
    let (_, pw) = eigen.omega::<P>(tau2, sigma2);
    let omega = omega_matrix(&pw, &model.v);
    let (vtb, diag) = second_moments::<P>(eigen, model, &omega, &|b| t_mat_vec::<P>(vt, b));
    let r = eigen.d2.len();
    let terms: Vec<f64> = (0..r)
        .map(|k| {
            let var = tau2 * eigen.d2[k] + sigma2;
            let x = eigen.vt_xty[k];
            0.5 * var.ln() - 0.5 * tau2 / sigma2 * (x * x) / var - vtb[k] * x / var
                + 0.5 * eigen.d2[k] / var * diag[k]
        })
        .collect();
    let neg_elbo = 0.5 * (eigen.n - r as f64) * sigma2.ln()
        + 0.5 / sigma2 * eigen.yty
        + reduce::sum::<P>(&terms, false);
    -neg_elbo
}

/// R's `if (a && b)` on two comparisons that may be NA: `None` where R stops.
fn r_and(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) => Some(false),
        (Some(true), b) => b,
        (None, Some(false)) => Some(false),
        (None, _) => None,
    }
}

fn positive(x: f64) -> Option<bool> {
    (!x.is_nan()).then_some(x > 0.0)
}

/// `update_variance_components` on the `inf` path: `theta` from `compute_theta_blup`, then
/// `mom_unmappable`'s method-of-moments `(sigma2, tau2)` from the 2 by 2 system it solves, or
/// `(x[1] / n, 0)` when either solution is not positive.
fn variance_components<P: OracleProfile>(
    eigen: &Eigen,
    model: &Model,
    vt: &Mat,
) -> Result<(f64, f64, Vec<f64>), Error> {
    let state = model.unmappable.inf().expect("an inf fit has its state");
    // compute_theta_blup, from the cached omega_var and XtOmegay.
    let b = unweighted_total::<P>(model);
    let vtb = t_mat_vec::<P>(vt, &b);
    let xt_omega_xb = eigen.omega_product::<P>(&vtb, &state.omega_var);
    let theta: Vec<f64> = state
        .xt_omega_y
        .iter()
        .zip(&xt_omega_xb)
        .map(|(y, x)| state.tau2 * (y - x))
        .collect();

    let omega = omega_matrix(&state.predictor_weights, &model.v);
    let (vtb, diag) = second_moments::<P>(eigen, model, &omega, &|b| cross_vec::<P>(&eigen.v, b));
    let d2_sq: Vec<f64> = eigen.d2.iter().map(|d| d * d).collect();
    let d2_sum = reduce::sum::<P>(&eigen.d2, false);
    let a = [eigen.n, d2_sum, d2_sum, reduce::sum::<P>(&d2_sq, false)];
    let sum_of = |f: &dyn Fn(usize) -> f64, len: usize| {
        reduce::sum::<P>(&(0..len).map(f).collect::<Vec<f64>>(), false)
    };
    let p = b.len();
    let r = eigen.d2.len();
    let x1 = eigen.yty - 2.0 * sum_of(&|j| b[j] * eigen.xty[j], p)
        + sum_of(&|k| eigen.d2[k] * diag[k], r);
    let x2 = sum_of(&|j| eigen.xty[j] * eigen.xty[j], p)
        - 2.0 * sum_of(&|k| vtb[k] * eigen.vt_xty[k] * eigen.d2[k], r)
        + sum_of(&|k| d2_sq[k] * diag[k], r);
    let sol = solve(
        MatRef::new(2, 2, &a).expect("2 by 2"),
        MatRef::new(2, 1, &[x1, x2]).expect("2 by 1"),
        DEFAULT_TOL,
    )
    .map_err(stop)?
    .into_vec();
    let (sigma2, tau2) = moment_estimate([sol[0], sol[1]], x1, eigen.n)?;
    Ok((sigma2, tau2, theta))
}

/// `mom_unmappable`'s choice: the solution `(sigma2, tau2)` when both are positive, else
/// `(x[1] / n, 0)`. A NaN component stops R in its `if`, unless the other is not positive.
fn moment_estimate(sol: [f64; 2], x1: f64, n: f64) -> Result<(f64, f64), Error> {
    match r_and(positive(sol[0]), positive(sol[1])) {
        Some(true) => Ok((sol[0], sol[1])),
        Some(false) => Ok((x1 / n, 0.0)),
        None => Err(na_condition()),
    }
}

/// The SER of effect `l` on the `inf` path: `optimize_prior_variance` over V on [0, 1] on the
/// linear scale, with the Omega-weighted objective `-logSumExp(...)` of `neg_loglik`, and the
/// rest of the Gaussian scalar-prior SER at residual variance 1.
fn ser<P: OracleProfile>(
    input: &SerInput<'_>,
    v_init: f64,
    method: PriorMethod,
    check_null_threshold: f64,
    mixture: Option<&Mixture<'_>>,
) -> Result<SerOutput, MissingValue> {
    let stats = SerStats::of(input);
    let inflation = input.inflation;
    if let Some(mixture) = mixture {
        return Ok(mixture::single_effect_regression::<P>(
            mixture,
            &stats,
            input.log_prior_weights,
        ));
    }
    let (pw, r, lw) = (
        input.predictor_weights,
        input.residuals,
        input.log_prior_weights,
    );
    let mut scratch = vec![0.0; pw.len()];
    // neg_loglik.ss / neg_loglik.individual on the inf path; infl is 1 without inflation.
    let infl = |j: usize| inflation.map_or(1.0, |i| i[j]);
    let mut neg_loglik = |v: f64| {
        for (j, s) in scratch.iter_mut().enumerate() {
            let a = 1.0 + v * pw[j] / infl(j);
            *s = -0.5 * a.ln() + v * (r[j] * r[j]) / (2.0 * infl(j) * a) + lw[j];
        }
        -log_sum_exp(&scratch)
    };
    let (v, warnings) = match method {
        PriorMethod::Em | PriorMethod::None | PriorMethod::Simple => (v_init, Vec::new()),
        PriorMethod::Optim => {
            let opt = optim_brent::<P>(&mut neg_loglik, V_BOUNDS.0, V_BOUNDS.1, SQRT_DBL_EPSILON)
                .expect("the bounds and reltol are finite constants");
            let (opt_value, init_value) = (neg_loglik(opt.argmin), neg_loglik(v_init));
            match r_if(opt_value, init_value, |a, b| a > b) {
                Some(true) => (v_init, opt.warnings),
                Some(false) => (opt.argmin, opt.warnings),
                None => {
                    return Err(MissingValue {
                        warnings: opt.warnings,
                    });
                }
            }
        }
    };
    let (v, warnings) = if matches!(method, PriorMethod::Em | PriorMethod::None) {
        (v, warnings)
    } else {
        let checked = apply_null_check(v, check_null_threshold, warnings, |cand| {
            ser::lbf_model_at::<P>(&stats, lw, cand, &mut scratch)
        })?;
        (checked.v, checked.warnings)
    };
    Ok(ser::ser_at_v::<P>(&stats, lw, v, method, warnings))
}

/// The refusal where susieR's fit turns to NaN once the moment update's `x[1] / n` is not
/// positive and the lower bound leaves `sigma2 = 0` with `tau2 = 0`, so that every `omega_var`
/// is 0. The next `optim` search then stops by accident on a NaN comparison, and EM or `simple`
/// return a fit whose `theta` is NaN (`oracle/probes/inf-combinations.R`). Without prior
/// estimation, or when that update is the last, susieR returns a fit, and so does the port.
fn zero_residual_variance() -> Error {
    unsupported(
        "unmappable_effects = \"inf\" where the moment update leaves sigma2 = 0 and tau2 = 0 \
         (susieR then stops by accident with \"missing value where TRUE/FALSE needed\", or \
         returns a theta of NaN; seen in susie_rss with n + 1 < p or without n)",
    )
}

/// The IBSS mode of a SuSiE-inf fit: each effect's update in the Omega-weighted eigenspace, the
/// ELBO of `compute_elbo_inf`, and the moment update of `sigma2`, `tau2` and `theta` with the
/// omega caches for the next iteration. It keeps no products: each update computes the fitted
/// values of every effect from scratch.
pub(crate) struct InfMode<'a, M> {
    eigen: &'a Eigen,
    methods: M,
    vt: Mat,
    prior: SerPrior<'a>,
}

impl<'a, M: DataMethods> InfMode<'a, M> {
    pub(crate) fn new<P: OracleProfile>(
        eigen: &'a Eigen,
        methods: M,
        params: &'a Params,
        model: &Model,
    ) -> Self {
        InfMode {
            eigen,
            methods,
            vt: eigen.v.transpose(),
            prior: SerPrior::of::<P>(params, model),
        }
    }
}

impl<M: DataMethods> Mode for InfMode<'_, M> {
    type Methods = M;
    type ObjState = ();

    fn methods(&self) -> &M {
        &self.methods
    }

    fn methods_mut(&mut self) -> &mut M {
        &mut self.methods
    }

    /// One `single_effect_update(data, params, model, l)` on the `inf` path.
    fn update_effect<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        l: usize,
        mismatch: Option<&mut Mismatch>,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        let p = model.alpha.ncol();
        let (method, check_null_threshold) = (self.prior.method, self.prior.check_null_threshold);
        let mixture = self.prior.mixture.as_ref();
        // compute_residuals: b_minus_l = colSums(sw * alpha * mu) - sw_l * alpha[l, ] * mu[l, ].
        let sw_l = model.slot.as_ref().map_or(1.0, |slot| slot.weights[l]);
        let mut b = finalize::sparse_effect::<P>(model);
        let (alpha, mu) = (model.alpha.as_ref(), model.mu.as_ref());
        for (j, total) in b.iter_mut().enumerate() {
            *total -= sw_l * alpha.get(l, j) * mu.get(l, j);
        }
        let state = model.unmappable.inf().expect("an inf fit has its state");
        let vtb = cross_vec::<P>(&self.eigen.v, &b);
        let xt_omega_xb = self.eigen.omega_product::<P>(&vtb, &state.omega_var);
        let residuals: Vec<f64> = state
            .xt_omega_y
            .iter()
            .zip(&xt_omega_xb)
            .map(|(y, x)| y - x)
            .collect();
        // compute_residuals: R inflation from the standard (non-Omega) quantities.
        let inflation = match (mismatch.as_deref(), self.methods.mismatch_ref()) {
            (Some(mismatch), Some(reference)) => {
                mismatch.check_residuals(&reference, model.sigma2)?;
                passes.computed += 1;
                let fitted = self.methods.multiply::<P>(&b);
                mismatch.inf_inflation::<P>(&reference, &b, &fitted, model.sigma2)
            }
            _ => None,
        };
        let input = SerInput {
            residuals: &residuals,
            predictor_weights: &state.predictor_weights,
            residual_variance: 1.0,
            log_prior_weights: &self.prior.log_prior_weights,
            inflation: inflation.as_deref(),
        };
        let v_init = model.v[l];
        let ser_out = ser::<P>(&input, v_init, method, check_null_threshold, mixture);
        let mut out = match ser_out {
            Ok(out) => {
                if let Some(mismatch) = mismatch {
                    mismatch.record(l, model.alpha.nrow(), &input, &self.prior, v_init, &out);
                    mismatch.keep(inflation);
                }
                out
            }
            Err(missing) => {
                log.extend(missing.warnings.into_iter().map(Message::r_warning));
                if model.sigma2 == 0.0 {
                    return Err(zero_residual_variance());
                }
                return Err(na_condition());
            }
        };
        log.extend(out.warnings.iter().copied().map(Message::r_warning));
        if let Some(grid) = out.lbf_grid.take() {
            if out.mu.iter().any(|m| m.is_nan()) {
                return Err(unsupported(
                    "prior_variance_grid with a variable that has no variance under \
                     unmappable_effects = \"inf\"",
                ));
            }
            model.lbf_grid[l] = Some(grid);
        }
        // SER_posterior_e_loglik on the inf path, then compute_kl.default.
        let eb: Vec<f64> = (0..p).map(|j| out.alpha[j] * out.mu[j]).collect();
        let eb_r: Vec<f64> = eb.iter().zip(&residuals).map(|(e, r)| e * r).collect();
        let pw_eb2: Vec<f64> = (0..p)
            .map(|j| state.predictor_weights[j] * (out.alpha[j] * out.mu2[j]))
            .collect();
        let e_loglik =
            -0.5 * (-2.0 * reduce::sum::<P>(&eb_r, false) + reduce::sum::<P>(&pw_eb2, false));
        model.store_ser(l, &out);
        model.kl[l] = -out.lbf_model + e_loglik;
        model.v[l] = out.v;

        // update_fitted_values: the fit of every effect plus theta, from scratch.
        let total = finalize::total_effect::<P>(model);
        passes.computed += 1;
        model.fitted = self.methods.multiply::<P>(&total);
        Ok(())
    }

    fn kept_product(&self, _l: usize) -> Option<&[f64]> {
        None
    }

    fn validate_prior(
        &self,
        params: &Params,
        model: &Model,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        validate_prior(self.eigen, params, model, log)
    }

    fn objective<P: OracleProfile>(
        &mut self,
        model: &Model,
        _mismatch: Option<&Mismatch>,
        _passes: &mut Passes,
    ) -> (f64, ()) {
        (objective::<P>(self.eigen, model, &self.vt), ())
    }

    /// With no kept products, a cycle's average leaves nothing to reset.
    fn update_variance<P: OracleProfile>(
        &mut self,
        params: &Params,
        model: &mut Model,
        _averaged: bool,
        _obj_state: (),
        passes: &mut Passes,
        _log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        // update_model_variance: estimate_residual_variance is always TRUE here.
        let (sigma2, tau2, theta) = variance_components::<P>(self.eigen, model, &self.vt)?;
        model.sigma2 = clamp_sigma2(sigma2, params);
        // update_derived_quantities: the omega caches, then the fitted values with theta.
        model.unmappable = UnmappableState::Inf(self.eigen.state::<P>(
            tau2,
            model.sigma2,
            theta,
            self.eigen.column,
        ));
        let total = finalize::total_effect::<P>(model);
        passes.computed += 1;
        model.fitted = self.methods.multiply::<P>(&total);
        Ok(())
    }

    fn finish(&self, model: &Model) -> Result<(), Error> {
        if model
            .unmappable
            .inf()
            .is_some_and(|inf| inf.theta.iter().any(|t| t.is_nan()))
        {
            return Err(zero_residual_variance());
        }
        Ok(())
    }
}

/// `validate_prior.ss` with `check_prior`, which reads the model's predictor weights: on the
/// `inf` path those of `X' Omega^-1 X`. Individual data checks nothing.
fn validate_prior(
    eigen: &Eigen,
    params: &Params,
    model: &Model,
    log: &mut Vec<Message>,
) -> Result<(), Error> {
    if params.check_prior != Some(true) {
        return Ok(());
    }
    let pw = &model
        .unmappable
        .inf()
        .expect("an inf fit has its state")
        .predictor_weights;
    super::ss_methods::check_prior(&eigen.xty, pw, model, log)
}

/// The `inf` setup of individual data: `configure_data.individual`.
pub(crate) fn individual<P: OracleProfile>(
    data: &IndividualData<'_>,
) -> Result<UnmappableSetup<'static>, Error> {
    Ok(UnmappableSetup::Inf {
        eigen: Eigen::of_individual::<P>(data)?,
        keeps_omega: true,
    })
}

/// The `inf` setup of sufficient statistics (shared by `susie_ss` and `susie_rss`):
/// `configure_data.ss`.
pub(crate) fn sufficient_stats<P: OracleProfile>(
    data: &SsData<'_>,
    log: &mut Vec<Message>,
) -> Result<UnmappableSetup<'static>, Error> {
    Ok(UnmappableSetup::Inf {
        eigen: Eigen::of_ss::<P>(data, log)?,
        keeps_omega: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r_and_follows_r() {
        assert_eq!(r_and(Some(true), Some(true)), Some(true));
        assert_eq!(r_and(Some(false), None), Some(false));
        assert_eq!(r_and(None, Some(false)), Some(false));
        assert_eq!(r_and(None, Some(true)), None);
        assert_eq!(r_and(Some(true), None), None);
    }

    #[test]
    fn mom_falls_back_to_tau2_zero_when_a_solution_is_not_positive() {
        assert_eq!(moment_estimate([0.5, 0.25], 30.0, 10.0), Ok((0.5, 0.25)));
        assert_eq!(moment_estimate([0.5, -0.25], 30.0, 10.0), Ok((3.0, 0.0)));
        assert_eq!(moment_estimate([-0.5, 0.25], 30.0, 10.0), Ok((3.0, 0.0)));
        assert_eq!(moment_estimate([0.5, 0.0], 30.0, 10.0), Ok((3.0, 0.0)));
        assert_eq!(
            moment_estimate([f64::NAN, -1.0], 30.0, 10.0),
            Ok((3.0, 0.0))
        );
        assert_eq!(
            moment_estimate([f64::NAN, 1.0], 30.0, 10.0),
            Err(na_condition())
        );
    }
}
