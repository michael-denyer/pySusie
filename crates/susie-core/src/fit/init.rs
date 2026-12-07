//! `model_init`: starting a fit from another fit's posterior.
//!
//! Derived from: susieR 4134b03 `R/susie_utils.R` (`validate_init`, `adjust_L`,
//! `extract_model_init_fields`, `prune_single_effects`, `add_null_effect`),
//! `R/iterative_bayesian_stepwise_selection.R` (the `model_init` branch of
//! `ibss_initialize.default`) and `R/susie_get_functions.R` (`susie_init_coef`).
//! `fit::mismatch` restores the one-effect diagnostics a `model_init` carries.
//!
//! An empty `alpha` is refused as invalid input, where R warns twice and starts cold.
//!
//! `prune_single_effects` never removes an effect in 2.0.0: it only drops `sets` and, when `L`
//! exceeds the number of effects, appends null effects.

use super::finalize::SusieFit;
use crate::data::messages::{self, na_condition, r_double_str, stop, unsupported};
use crate::data::params::ModelInit;
use crate::data::{Class, Error, Message};
use crate::rmath::NA_REAL;
use crate::rmath::mat::Mat;

impl ModelInit {
    /// The fields of a fit that `model_init = fit` reads.
    pub fn from_fit(fit: &SusieFit) -> ModelInit {
        ModelInit {
            alpha: fit.alpha.clone(),
            mu: fit.mu.clone(),
            mu2: fit.mu2.clone(),
            v: Some(fit.v.clone().into()),
            sigma2: Some(vec![fit.sigma2].into()),
            pi: Some(fit.pi.data.to_vec()),
            ser_model: fit.mismatch.as_ref().and_then(|m| m.ser_model.clone()),
            mismatch_init: fit
                .mismatch
                .as_ref()
                .and_then(|m| m.init.as_ref().map(|i| i.record.clone())),
        }
    }

    /// `add_null_effect(model_init, V)`: one more effect with a uniform alpha and zero mean.
    pub(crate) fn add_null_effect(&mut self, v: f64) {
        (self.alpha, self.mu, self.mu2) = self.with_null_rows(1);
        self.v
            .get_or_insert_with(|| Vec::new().into())
            .value
            .push(v);
    }

    /// `alpha`, `mu` and `mu2` with `extra` more effects of uniform alpha and zero mean.
    fn with_null_rows(&self, extra: usize) -> (Mat, Mat, Mat) {
        let p = self.alpha.ncol();
        (
            with_rows(&self.alpha, extra, 1.0 / p as f64),
            with_rows(&self.mu, extra, 0.0),
            with_rows(&self.mu2, extra, 0.0),
        )
    }
}

/// `rbind(m, matrix(value, extra, ncol(m)))`.
fn with_rows(m: &Mat, extra: usize, value: f64) -> Mat {
    let (rows, cols) = (m.nrow(), m.ncol());
    let mut data = Vec::with_capacity((rows + extra) * cols);
    for j in 0..cols {
        data.extend_from_slice(m.as_ref().col(j));
        data.extend(std::iter::repeat_n(value, extra));
    }
    Mat::from_vec(rows + extra, cols, data).expect("rows + extra by cols")
}

/// `susie_init_coef(coef_index, coef_value, p)`: one effect per coefficient, with all of its
/// alpha on that variable and its mean at the coefficient. `coef_index` is 1-based, as in R,
/// where an index of 0 assigns nothing and `None` is R's `NA`.
pub fn susie_init_coef(
    coef_index: &[Option<usize>],
    coef_value: &[f64],
    p: usize,
) -> Result<ModelInit, Error> {
    susie_init_coef_numeric(coef_index, coef_value, p as f64, &mut Vec::new())
}

/// With R's numeric `p`, the index check precedes its coercion to a matrix dimension.
pub fn susie_init_coef_numeric(
    coef_index: &[Option<usize>],
    coef_value: &[f64],
    p: f64,
    messages: &mut Vec<Message>,
) -> Result<ModelInit, Error> {
    let l = coef_index.len();
    if l == 0 {
        return Err(stop("Need at least one non-zero effect"));
    }
    if coef_value.contains(&0.0) {
        return Err(stop(
            "Input coef_value must be non-zero for all its elements",
        ));
    }
    if coef_value.iter().any(|v| v.is_nan()) {
        return Err(na_condition());
    }
    if l != coef_value.len() {
        return Err(stop(
            "Inputs coef_index and coef_value must of the same length",
        ));
    }
    // R's `max(coef_index)` is NA when any index is.
    let coef_index: Vec<usize> = coef_index
        .iter()
        .copied()
        .collect::<Option<_>>()
        .ok_or_else(na_condition)?;
    if p.is_nan() {
        return Err(na_condition());
    }
    if coef_index.iter().any(|&i| i as f64 > p) {
        return Err(stop("Input coef_index exceeds the boundary of p"));
    }
    if p >= f64::from(i32::MAX) + 1.0 {
        messages.push(Message::r_warning(
            "NAs introduced by coercion to integer range",
        ));
        return Err(stop("invalid 'ncol' value (too large or NA)"));
    }
    let p = p as usize;
    let mut alpha = Mat::zeros(l, p);
    let mut mu = Mat::zeros(l, p);
    for (i, (&index, &value)) in coef_index.iter().zip(coef_value).enumerate() {
        if index > 0 {
            alpha.data_mut()[i + (index - 1) * l] = 1.0;
            mu.data_mut()[i + (index - 1) * l] = value;
        }
    }
    let squares = mu.data().iter().map(|m| m * m).collect();
    Ok(ModelInit {
        alpha,
        mu2: Mat::from_vec(l, p, squares).expect("l by p"),
        mu,
        v: None,
        sigma2: None,
        pi: None,
        ser_model: None,
        mismatch_init: None,
    })
}

fn all_finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

fn same_shape(a: &Mat, b: &Mat) -> bool {
    a.nrow() == b.nrow() && a.ncol() == b.ncol()
}

/// `validate_init(data, params)`, in R's order. The class and type checks cannot fail here.
fn validate_init(init: &ModelInit) -> Result<(), Error> {
    if !all_finite(init.alpha.data()) {
        return Err(stop("model_init$alpha contains NA/Inf values"));
    }
    if !all_finite(init.mu.data()) {
        return Err(stop("model_init$mu contains NA/Inf values"));
    }
    if !all_finite(init.mu2.data()) {
        return Err(stop("model_init$mu2 contains NA/Inf values"));
    }
    if init.v.as_ref().is_some_and(|v| !all_finite(&v.value)) {
        return Err(stop("model_init$V contains NA/Inf values"));
    }
    if init.sigma2.as_ref().is_some_and(|s| !all_finite(&s.value)) {
        return Err(stop("model_init$sigma2 contains NA/Inf"));
    }
    if init.pi.as_deref().is_some_and(|w| !all_finite(w)) {
        return Err(stop("model_init$pi contains NA/Inf"));
    }
    if init.alpha.data().is_empty() {
        return Err(Error::Invalid("model_init$alpha has no entries".into()));
    }
    if init.alpha.data().iter().any(|&a| !(0.0..=1.0).contains(&a)) {
        return Err(stop(
            "model_init$alpha has invalid values outside range [0,1]; please check your input",
        ));
    }
    if !same_shape(&init.mu, &init.alpha) {
        return Err(stop(
            "model_init$mu and model_init$alpha dimensions do not match",
        ));
    }
    if !same_shape(&init.mu2, &init.alpha) {
        return Err(stop(
            "model_init$mu2 and model_init$alpha dimensions do not match",
        ));
    }
    if let Some(v) = &init.v {
        if v.value.len() != init.alpha.nrow() {
            return Err(stop(format!(
                "length(model_init$V) ({}) does not equal nrow(model_init$alpha) ({})",
                v.value.len(),
                init.alpha.nrow()
            )));
        }
        if !v.storage.is_numeric() {
            return Err(stop("model_init$V must be numeric"));
        }
        if v.value.iter().any(|&x| x < 0.0) {
            return Err(stop("model_init$V has at least one negative value"));
        }
    }
    if let Some(sigma2) = &init.sigma2 {
        if !sigma2.storage.is_numeric() {
            return Err(stop("model_init$sigma2 must be numeric"));
        }
        // `if (sigma2 < 0)` fails by accident on any length but one.
        let [value] = sigma2.value[..] else {
            return Err(unsupported(messages::SIGMA2_NOT_ONE_VALUE));
        };
        if value < 0.0 {
            return Err(stop("model_init$sigma2 is negative"));
        }
    }
    if init
        .pi
        .as_ref()
        .is_some_and(|w| w.len() != init.alpha.ncol())
    {
        return Err(stop(
            "model_init$pi should have the same length as the number of columns in \
             model_init$alpha",
        ));
    }
    Ok(())
}

/// What `ibss_initialize` takes from `model_init` once `L` is settled.
pub(crate) struct Start {
    /// The number of effects, at least the number `model_init` holds.
    pub l: usize,
    pub alpha: Mat,
    pub mu: Mat,
    pub mu2: Mat,
    /// Absent when `model_init` has no `V` and needs no new effects.
    pub v: Option<Vec<f64>>,
    /// Kept only with `estimate_residual_variance`.
    pub sigma2: Option<f64>,
}

/// The `model_init` branch of `ibss_initialize.default`: validate, drop an uninformative start,
/// then `adjust_L`. `l` is `params$L` capped at p, and `prior_variance(L)` is
/// `expand_scaled_prior_variance(scaled_prior_variance, var_y, L)`.
///
/// Returns `None` when `V` and `mu` are both all zero or absent, which R treats as no
/// `model_init` at all.
pub(crate) fn start(
    init: &ModelInit,
    l: f64,
    estimate_residual_variance: bool,
    prior_variance: impl Fn(usize) -> Vec<f64>,
    log: &mut Vec<Message>,
) -> Result<Option<Start>, Error> {
    validate_init(init)?;
    let zero = |x: &[f64]| x.iter().all(|&v| v == 0.0);
    if init.v.as_ref().is_none_or(|v| zero(&v.value)) && zero(init.mu.data()) {
        return Ok(None);
    }
    let effects = init.alpha.nrow();
    // R compares and prints L as the double it is, then truncates it where it counts rows.
    let requested = if effects as f64 > l {
        log.push(Message::hint(format!(
            "Requested L = {} is smaller than the {effects} effects in model_init after \
             pruning; using L = {effects} instead.",
            r_double_str(l)
        )));
        effects as f64
    } else {
        l
    };
    let sigma2 = init
        .sigma2
        .as_ref()
        .and_then(|s| s.value.first().copied())
        .filter(|_| estimate_residual_variance);
    if requested == effects as f64 {
        return Ok(Some(Start {
            l: effects,
            alpha: init.alpha.clone(),
            mu: init.mu.clone(),
            mu2: init.mu2.clone(),
            v: init.v.as_ref().map(|v| v.value.clone()),
            sigma2,
        }));
    }
    log.push(Message {
        class: Class::Message,
        text: format!(
            "Specified number of effects L = {shown} is greater the number of effects {effects} \
             in input SuSiE model. The SuSiE model will be expanded to have {shown} effects.\n",
            shown = r_double_str(requested)
        ),
    });
    let l = requested as usize;
    let (alpha, mu, mu2) = init.with_null_rows(l - effects);
    // `V[1:num_effects] <- model_init$V`, which lengthens a shorter V.
    let mut v = prior_variance(l);
    if v.len() > 1 {
        if let Some(given) = &init.v {
            if v.len() < effects {
                v.resize(effects, NA_REAL);
            }
            v[..effects].copy_from_slice(&given.value);
        }
    } else {
        v = vec![v.first().copied().unwrap_or(NA_REAL); l];
    }
    Ok(Some(Start {
        l,
        alpha,
        mu,
        mu2,
        v: Some(v),
        sigma2,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_coef_puts_each_effect_on_its_variable() {
        let init = susie_init_coef(&[Some(2), Some(5)], &[0.5, -1.25], 6).unwrap();
        assert_eq!((init.alpha.nrow(), init.alpha.ncol()), (2, 6));
        assert_eq!(init.alpha.as_ref().get(0, 1), 1.0);
        assert_eq!(init.mu.as_ref().get(1, 4), -1.25);
        assert_eq!(init.mu2.as_ref().get(1, 4), 1.5625);
        assert_eq!(init.alpha.data().iter().filter(|&&a| a == 1.0).count(), 2);
        assert!(init.v.is_none() && init.sigma2.is_none() && init.pi.is_none());
    }

    #[test]
    fn init_coef_rejects_what_r_rejects() {
        let text = |r: Result<ModelInit, Error>| match r {
            Err(Error::Stop(t)) => t,
            other => panic!("expected an R error, got {other:?}"),
        };
        assert_eq!(
            text(susie_init_coef(&[], &[], 4)),
            "Need at least one non-zero effect"
        );
        assert_eq!(
            text(susie_init_coef(&[Some(1), Some(2)], &[1.0, 0.0], 4)),
            "Input coef_value must be non-zero for all its elements"
        );
        assert_eq!(
            text(susie_init_coef(&[Some(1), Some(2)], &[1.0], 4)),
            "Inputs coef_index and coef_value must of the same length"
        );
        assert_eq!(
            text(susie_init_coef(&[Some(1), Some(5)], &[1.0, 2.0], 4)),
            "Input coef_index exceeds the boundary of p"
        );
        // A missing index is R's NA in max(coef_index), after the value and length checks.
        assert_eq!(
            text(susie_init_coef(&[Some(9), None], &[1.0, 2.0], 4)),
            "missing value where TRUE/FALSE needed"
        );
        assert_eq!(
            text(susie_init_coef(&[None], &[0.0], 4)),
            "Input coef_value must be non-zero for all its elements"
        );
        assert_eq!(
            text(susie_init_coef(&[None], &[1.0, 2.0], 4)),
            "Inputs coef_index and coef_value must of the same length"
        );
    }

    #[test]
    fn init_start_expands_to_the_requested_effects() {
        let init = susie_init_coef(&[Some(1), Some(3)], &[1.0, 2.0], 4).unwrap();
        let mut log = Vec::new();
        let start = start(&init, 4.0, true, |l| vec![0.5; l], &mut log)
            .unwrap()
            .expect("an informative start");
        assert_eq!(start.l, 4);
        assert_eq!(start.alpha.as_ref().get(3, 0), 0.25);
        assert_eq!(start.mu.as_ref().get(2, 2), 0.0);
        assert_eq!(start.v, Some(vec![0.5; 4]));
        assert_eq!(log.len(), 1);
        assert!(log[0].text.starts_with("Specified number of effects L = 4"));
    }

    #[test]
    fn init_start_is_cold_when_v_and_mu_are_zero() {
        let mut init = susie_init_coef(&[Some(1)], &[1.0], 3).unwrap();
        init.mu = Mat::zeros(1, 3);
        init.mu2 = Mat::zeros(1, 3);
        let started = start(&init, 2.0, true, |l| vec![0.5; l], &mut Vec::new()).unwrap();
        assert!(started.is_none());
    }

    #[test]
    fn init_start_keeps_more_effects_than_requested() {
        let init = susie_init_coef(&[Some(1), Some(2), Some(3)], &[1.0, 1.0, 1.0], 3).unwrap();
        let mut log = Vec::new();
        let start = start(&init, 2.0, false, |l| vec![0.5; l], &mut log)
            .unwrap()
            .unwrap();
        assert_eq!(start.l, 3);
        assert_eq!(
            log[0].text,
            "HINT: Requested L = 2 is smaller than the 3 effects in model_init after pruning; \
             using L = 3 instead.\n"
        );
    }
}
