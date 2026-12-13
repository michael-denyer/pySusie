//! Optional scalar-prior callbacks.
//!
//! Derived from: susieR 4134b03 `R/single_effect_regression.R`
//! (`pre_loglik_prior_hook.default` and `post_loglik_prior_hook.default`).

use super::ibss::{Model, prior_method, row};
use super::prior::{PriorMethod, em_update};
use super::ser::{self, SerStats};
use crate::data::messages::{na_condition, unsupported};
use crate::data::params::{Params, Unmappable};
use crate::data::{Error, Message};
use crate::rmath::profile::OracleProfile;

#[derive(Clone, Copy)]
pub enum HookPhase {
    Pre,
    Post,
}

#[derive(Clone, Copy)]
pub struct HookCall<'a> {
    pub phase: HookPhase,
    pub model: &'a Model,
    pub stats: &'a SerStats,
    pub effect: usize,
    pub variance: f64,
}

pub struct HookReply {
    pub variance: f64,
    pub model: Option<Box<Model>>,
}

pub trait PriorHooks: Send {
    /// Returning `None` delegates to the built-in hook.
    fn call(&mut self, call: HookCall<'_>) -> Result<Option<HookReply>, Error>;
}

#[derive(Default)]
pub(crate) struct ModelEdit {
    pub active: bool,
    pub others: bool,
    pub prior: bool,
}

/// Apply the posterior and prior fields that a scalar hook can replace without rebuilding data.
pub(crate) fn adopt_model(
    current: &mut Model,
    replacement: Model,
    effect: usize,
) -> Result<ModelEdit, Error> {
    let rows = current.alpha.nrow();
    let cols = current.alpha.ncol();
    let matches = |m: &crate::rmath::mat::Mat| m.nrow() == rows && m.ncol() == cols;
    if !matches(&replacement.alpha)
        || !matches(&replacement.mu)
        || !matches(&replacement.mu2)
        || replacement.v.len() != rows
        || replacement.kl.len() != rows
        || replacement.pi.data.len() != cols
    {
        return Err(Error::Invalid(
            "prior hook changed the model dimensions".into(),
        ));
    }
    let mut edit = ModelEdit {
        prior: !super::model::same_bits(&current.pi.data, &replacement.pi.data),
        ..ModelEdit::default()
    };
    for (old, new) in [
        (&current.alpha, &replacement.alpha),
        (&current.mu, &replacement.mu),
    ] {
        for (i, (a, b)) in old.data().iter().zip(new.data()).enumerate() {
            if a.to_bits() != b.to_bits() {
                if i % rows == effect {
                    edit.active = true;
                } else {
                    edit.others = true;
                }
            }
        }
    }
    current.alpha = replacement.alpha;
    current.mu = replacement.mu;
    current.mu2 = replacement.mu2;
    current.v = replacement.v;
    current.kl = replacement.kl;
    current.pi = replacement.pi;
    Ok(edit)
}

pub fn default_hook<P: OracleProfile>(
    params: &Params,
    call: HookCall<'_>,
    log: &mut Vec<Message>,
) -> Result<f64, Error> {
    let HookCall {
        phase,
        model,
        stats,
        effect,
        variance,
    } = call;
    if effect >= model.alpha.nrow() {
        return Err(Error::Invalid("effect index is out of range".into()));
    }
    let p = model.alpha.ncol();
    if stats.betahat.len() != p || stats.shat2.len() != p || stats.moments_betahat.len() != p {
        return Err(Error::Invalid(
            "SER statistics must match the predictor count".into(),
        ));
    }
    let method = prior_method(params.prior.method());
    match (phase, method) {
        (HookPhase::Pre, PriorMethod::Optim | PriorMethod::Simple) => {
            if params.unmappable_effects == Unmappable::Inf {
                return Err(unsupported(
                    "standalone pre_loglik_prior_hook for SuSiE-inf",
                ));
            }
            let log_weights = ser::log_prior_weights(&model.pi.data);
            match ser::pre_prior::<P>(
                stats,
                &log_weights,
                variance,
                method,
                params.check_null_threshold,
            ) {
                Ok(update) => {
                    log.extend(update.warnings.into_iter().map(Message::r_warning));
                    Ok(update.v)
                }
                Err(missing) => {
                    log.extend(missing.warnings.into_iter().map(Message::r_warning));
                    Err(na_condition())
                }
            }
        }
        (HookPhase::Post, PriorMethod::Em) => Ok(em_update::<P>(
            &row(&model.alpha, effect),
            &row(&model.mu2, effect),
        )),
        _ => Ok(variance),
    }
}
