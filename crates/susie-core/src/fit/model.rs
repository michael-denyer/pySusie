//! The in-flight IBSS `Model`, its `UnmappableState`, and row/slot-weight matrix helpers.
//!
//! Derived from: susieR 4134b03 `R/model_methods.R` (`initialize_matrices.default`),
//! `R/single_effect_regression.R` (`single_effect_update`) and
//! `R/iterative_bayesian_stepwise_selection.R` (`recompute_fitted_weighted`).

use super::ash::AshState;
use super::elbo::hadamard;
use super::ibss::{DataMethods, INVALID_TIMES};
use super::inf::InfState;
use super::init;
use super::nig::NigState;
use super::ser::SerOutput;
use super::slot::SlotState;
use crate::data::messages::{self, na_condition, stop};
use crate::data::params::{self, Params};
use crate::data::{Error, Message, RNum, Vector};
use crate::rmath::NA_REAL;
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// Unmappable-effect state on [`Model`]: mutually exclusive between `inf` and `ash`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum UnmappableState {
    #[default]
    None,
    /// `tau2`, `theta` and the omega caches, for `unmappable_effects = "inf"`.
    Inf(InfState),
    /// `tau2`, `theta`, `ash_pi`, the fit of `theta` and masking state, for SuSiE-ash.
    Ash(AshState),
}

impl UnmappableState {
    pub(crate) fn inf(&self) -> Option<&InfState> {
        match self {
            UnmappableState::Inf(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn ash(&self) -> Option<&AshState> {
        match self {
            UnmappableState::Ash(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn ash_mut(&mut self) -> Option<&mut AshState> {
        match self {
            UnmappableState::Ash(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn theta(&self) -> Option<&[f64]> {
        match self {
            UnmappableState::Inf(s) => Some(&s.theta),
            UnmappableState::Ash(s) => Some(&s.theta),
            UnmappableState::None => None,
        }
    }

    pub(crate) fn tau2(&self) -> Option<f64> {
        match self {
            UnmappableState::Inf(s) => Some(s.tau2),
            UnmappableState::Ash(s) => Some(s.tau2),
            UnmappableState::None => None,
        }
    }
}

/// The `model` object of an individual-data fit, with its L by p matrices in R's column-major
/// layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub alpha: Mat,
    pub mu: Mat,
    pub mu2: Mat,
    pub v: Vec<f64>,
    pub kl: Vec<f64>,
    pub lbf: Vec<f64>,
    pub lbf_variable: Mat,
    pub sigma2: f64,
    /// `model$pi`, the prior weights.
    pub pi: Vector<'static>,
    /// `0`, or `data$p` when the last column of `X` is the null column.
    pub null_index: RNum,
    /// `model$Xr` for individual data, the fitted values on the centered scale, and
    /// `model$XtXr` for sufficient statistics.
    pub fitted: Vec<f64>,
    pub converged: bool,
    /// Set only by the alpha and PIP convergence check, when it converges.
    pub convergence_reason: Option<String>,
    /// What the NIG residual method adds, for a fit that uses it.
    pub nig: Option<NigState>,
    /// `model$lbf_grid` of a fit with a fixed mixture prior: one p by K matrix per effect, which
    /// that effect's first update fills. Empty for a scalar prior.
    pub lbf_grid: Vec<Option<Mat>>,
    /// `model$slot_weights` and `model$c_hat_state`, for a fit with a slot prior.
    pub slot: Option<SlotState>,
    /// Whether the model started from a `model_init` that `extract_model_init_fields` kept,
    /// which skips `initialize_R_mismatch`.
    pub warm_start: bool,
    /// Mutually-exclusive `unmappable_effects` state (`None`, `Inf`, or `Ash`).
    pub unmappable: UnmappableState,
}

impl Model {
    /// The 0-based null column, if `X` has one.
    pub(crate) fn null_column(&self) -> Option<usize> {
        let index = self.null_index.value();
        (index != 0.0).then(|| index as usize - 1)
    }

    /// Writes effect `l`'s SER posterior moments and log Bayes factors into `self`.
    pub(crate) fn store_ser(&mut self, l: usize, out: &SerOutput) {
        set_row(&mut self.alpha, l, &out.alpha);
        set_row(&mut self.lbf_variable, l, &out.lbf_variable);
        self.lbf[l] = out.lbf_model;
        set_row(&mut self.mu, l, &out.mu);
        set_row(&mut self.mu2, l, &out.mu2);
    }
}

pub(crate) fn filled(nrow: usize, ncol: usize, value: f64) -> Mat {
    Mat::from_vec(nrow, ncol, vec![value; nrow * ncol]).expect("the length is nrow * ncol")
}

/// Row `l` of an L by p matrix.
pub(crate) fn row(m: &Mat, l: usize) -> Vec<f64> {
    let m = m.as_ref();
    (0..m.ncol()).map(|j| m.get(l, j)).collect()
}

pub(crate) fn set_row(m: &mut Mat, l: usize, values: &[f64]) {
    let nrow = m.nrow();
    for (j, &v) in values.iter().enumerate() {
        m.data_mut()[l + j * nrow] = v;
    }
}

/// `alpha[l, ] * mu[l, ]`, effect l's posterior mean.
pub(crate) fn effect_mean(model: &Model, l: usize) -> Vec<f64> {
    row(&model.alpha, l)
        .iter()
        .zip(row(&model.mu, l))
        .map(|(x, y)| x * y)
        .collect()
}

/// Whether two vectors hold the same bits.
pub(crate) fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// `sw * alpha * m` for an L by p matrix `m`, in R's order of products, where `sw` is the slot
/// weight of each effect: `alpha * m` for a fit without a slot prior.
pub(crate) fn slot_weighted(model: &Model, m: &Mat) -> Mat {
    let weights = model.slot.as_ref().map(|slot| &slot.weights[..]);
    slot_weighted_by(weights, model, m)
}

/// [`slot_weighted`] with the given slot weights in place of the model's current ones.
pub(crate) fn slot_weighted_by(weights: Option<&[f64]>, model: &Model, m: &Mat) -> Mat {
    let Some(weights) = weights else {
        return hadamard(&model.alpha, m);
    };
    let l = model.alpha.nrow();
    let data = model
        .alpha
        .data()
        .iter()
        .zip(m.data())
        .enumerate()
        .map(|(k, (a, x))| weights[k % l] * a * x)
        .collect();
    Mat::from_vec(l, model.alpha.ncol(), data).expect("the product keeps the shape")
}

/// `get_slot_weight(model, l) * alpha[l, ] * mu[l, ]`, effect l's share of the total effect.
pub(crate) fn slot_weighted_mean(model: &Model, l: usize) -> Vec<f64> {
    let (alpha, mu) = (row(&model.alpha, l), row(&model.mu, l));
    match &model.slot {
        Some(slot) => (0..alpha.len())
            .map(|j| slot.weights[l] * alpha[j] * mu[j])
            .collect(),
        None => (0..alpha.len()).map(|j| alpha[j] * mu[j]).collect(),
    }
}

/// The coefficients whose fitted values `ibss_initialize` leaves on the model:
/// `colSums(alpha * mu)`, or under a slot prior `recompute_fitted_weighted`'s running sum of
/// each effect's weighted mean, which adds in plain doubles from 0.
pub(crate) fn start_effect<P: OracleProfile>(model: &Model) -> Vec<f64> {
    combined_effect::<P>(model, None)
}

/// Rebuild the coefficients after a posterior edit, optionally omitting the effect mid-update.
pub(super) fn combined_effect<P: OracleProfile>(model: &Model, exclude: Option<usize>) -> Vec<f64> {
    let Some(slot) = &model.slot else {
        let mut products = hadamard(&model.alpha, &model.mu);
        if let Some(l) = exclude {
            set_row(&mut products, l, &vec![0.0; model.alpha.ncol()]);
        }
        return reduce::col_sums::<P>(products.as_ref(), false);
    };
    let (alpha, mu) = (model.alpha.as_ref(), model.mu.as_ref());
    let mut b = vec![0.0; alpha.ncol()];
    for (ll, &c_hat) in slot.weights.iter().enumerate() {
        if Some(ll) == exclude {
            continue;
        }
        for (j, total) in b.iter_mut().enumerate() {
            *total += c_hat * alpha.get(ll, j) * mu.get(ll, j);
        }
    }
    b
}

/// Validates and resolves `params.residual_variance` (falling back to `var_y`).
fn resolve_residual_variance(params: &Params, var_y: f64) -> Result<f64, Error> {
    let residual_variance = match &params.residual_variance {
        None => var_y,
        Some(given) => match given.numeric(messages::RESIDUAL_VARIANCE_NOT_NUMERIC)?[..] {
            [value] => value,
            _ => return Err(stop(messages::RESIDUAL_VARIANCE_NOT_SCALAR)),
        },
    };
    if residual_variance.is_nan() {
        return Err(na_condition());
    }
    if residual_variance <= 0.0 {
        return Err(stop(
            "Residual variance sigma2 must be positive (is your var(Y) zero?).",
        ));
    }
    Ok(residual_variance)
}

/// `ibss_initialize.default`: `var_y` is `get_var_y(data)` and `p` is `data$p`. The messages of
/// `model_init` go to `log`.
pub(crate) fn initialize<P: OracleProfile, D: DataMethods>(
    methods: &D,
    var_y: f64,
    p_r: RNum,
    params: &Params,
    log: &mut Vec<Message>,
) -> Result<Model, Error> {
    let p = p_r.value() as usize;
    if params.l.is_nan() {
        return Err(na_condition());
    }
    let l = if (p as f64) < params.l {
        p
    } else {
        params.l.max(0.0) as usize
    };
    let residual_variance = resolve_residual_variance(params, var_y)?;
    // expand_scaled_prior_variance(scaled_prior_variance, scale, L).
    let expand = |scale: f64, l: usize| -> Vec<f64> {
        match params.scaled_prior_variance[..] {
            [scaled] => vec![scaled * scale; l],
            ref each => each.iter().map(|s| s * scale).collect(),
        }
    };
    // adjust_L pads a model_init with var_y, whatever the method.
    let prior_variance = |l: usize| expand(var_y, l);
    let start = match &params.model_init {
        Some(given) => {
            let capped = if (p as f64) < params.l {
                p as f64
            } else {
                params.l
            };
            init::start(
                given,
                capped,
                params.estimate_residual_variance,
                prior_variance,
                log,
            )?
        }
        None => None,
    };
    let l = start.as_ref().map_or(l, |s| s.l);
    if start.is_none() && params.l < 0.0 {
        return Err(stop(INVALID_TIMES));
    }
    if l == 0 {
        return Err(Error::Invalid(format!(
            "L must be at least 1, got {}",
            params.l
        )));
    }
    // initialize_matrices: NIG fits on the scaled slab variance sigma0^2 / sigma^2, so its scale
    // is 1.
    let mut v = expand(if params.use_nig() { 1.0 } else { var_y }, l);
    // A V carried by model_init replaces this one, whatever its length.
    let replaced = start.as_ref().is_some_and(|s| s.v.is_some());
    if !replaced && v.len() != l {
        return Err(Error::Invalid(format!(
            "scaled_prior_variance has {} values for {l} effects",
            v.len()
        )));
    }
    let warm_start = start.is_some();
    let (alpha, mu, mu2, sigma2) = if let Some(start) = start {
        if start.alpha.ncol() != p {
            return Err(Error::Invalid(format!(
                "model_init has {} variables but the data has {p}",
                start.alpha.ncol()
            )));
        }
        if let Some(given) = &start.v
            && given.len() != l
        {
            return Err(Error::Invalid(format!(
                "model_init leaves {} prior variances for {l} effects",
                given.len()
            )));
        }
        v = start.v.unwrap_or(v);
        (
            start.alpha,
            start.mu,
            start.mu2,
            start.sigma2.unwrap_or(residual_variance),
        )
    } else {
        (
            filled(l, p, 1.0 / p as f64),
            Mat::zeros(l, p),
            Mat::zeros(l, p),
            residual_variance,
        )
    };
    let has_null = params.null_weight.is_some_and(|w| w != 0.0);
    let slot = match &params.slot_prior {
        Some(prior) => Some(SlotState::initialize::<P>(prior, l)?),
        None => None,
    };
    let mut model = Model {
        alpha,
        mu2,
        mu,
        v,
        kl: vec![NA_REAL; l],
        lbf: vec![NA_REAL; l],
        lbf_variable: filled(l, p, NA_REAL),
        sigma2,
        pi: params.prior_weights.clone(),
        null_index: if has_null { p_r } else { RNum::Dbl(0.0) },
        fitted: Vec::new(),
        converged: false,
        convergence_reason: None,
        // initialize_susie_model: rv = rep(1, L) and marginal_loglik = rep(NA, L).
        nig: params.use_nig().then(|| NigState {
            rv: vec![1.0; l],
            marginal_loglik: vec![NA_REAL; l],
            yy_residual: None,
        }),
        lbf_grid: if params.prior.method() == params::PriorMethod::FixedMixture {
            vec![None; l]
        } else {
            Vec::new()
        },
        slot,
        warm_start,
        unmappable: UnmappableState::None,
    };
    model.fitted = methods.reference_multiply::<P>(&start_effect::<P>(&model));
    Ok(model)
}
