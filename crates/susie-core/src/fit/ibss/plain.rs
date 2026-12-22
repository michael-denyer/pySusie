//! Gaussian, mixture and NIG updates for the plain and SuSiE-ash IBSS loop.
//!
//! Derived from: susieR 4134b03 `R/single_effect_regression.R` (`single_effect_update`,
//! `single_effect_regression`) and `R/iterative_bayesian_stepwise_selection.R`.

use super::{
    DataMethods, Mode, Model, Passes, SerContext, SerPrior, SerPriorKind, effect_mean, same_bits,
    start_effect, store_mixture_grid,
};
use crate::data::messages::na_condition;
use crate::data::params::{Params, PriorMethod};
use crate::data::{Error, Message};
use crate::fit::ash::Ash;
use crate::fit::elbo;
use crate::fit::hooks::{HookCall, HookPhase, ModelEdit, PriorHooks, adopt_model, default_hook};
use crate::fit::mismatch::Mismatch;
use crate::fit::mixture;
use crate::fit::model::combined_effect;
use crate::fit::nig::{self, Nig};
use crate::fit::ser::{self, SerInput, SerOutput};
use crate::rmath::profile::OracleProfile;

/// The IBSS mode of a plain or SuSiE-ash fit, with each effect's product kept from one update
/// to its next where the data type keeps products.
pub(crate) struct PlainMode<'a, 'b, D> {
    methods: D,
    ash: Option<&'a Ash<'b>>,
    prior: SerPrior<'a>,
    params: &'a Params,
    nig: Option<Nig>,
    /// Effect l's product from its last update, which its next update and `get_ER2` reuse.
    kept: Vec<Option<Vec<f64>>>,
    hooks: Option<&'a mut dyn PriorHooks>,
}

/// What `compute_residuals(data, params, model, l)` leaves for the rest of effect `l`'s update.
struct PartialFit<R> {
    /// The fitted values without the effect.
    fitted_without_l: Vec<f64>,
    residuals: Vec<f64>,
    raw: R,
    /// The effect's slot weight, which scales it in the fitted values.
    slot_weight: Option<f64>,
}

impl<'a, 'b, D: DataMethods> PlainMode<'a, 'b, D> {
    pub(crate) fn new<P: OracleProfile>(
        methods: D,
        ash: Option<&'a Ash<'b>>,
        params: &'a Params,
        model: &Model,
    ) -> Self {
        // The initialization multiplied the starting coefficients. An effect whose own
        // alpha * mu holds the same bits, as every effect does on the default start where mu is
        // 0, starts from that product.
        let total = start_effect::<P>(model);
        let kept = (0..model.alpha.nrow())
            .map(|l| {
                (D::KEEPS_PRODUCTS && same_bits(&effect_mean(model, l), &total))
                    .then(|| model.fitted.clone())
            })
            .collect();
        let nig = Nig::of(params, methods.n());
        PlainMode {
            methods,
            ash,
            prior: SerPrior::of::<P>(params, model),
            params,
            nig,
            kept,
            hooks: None,
        }
    }

    pub(crate) fn with_hooks(mut self, hooks: &'a mut dyn PriorHooks) -> Self {
        self.hooks = Some(hooks);
        self
    }

    fn apply_hook<P: OracleProfile>(
        &mut self,
        phase: HookPhase,
        model: &mut Model,
        stats: &ser::SerStats,
        effect: usize,
        variance: f64,
        log: &mut Vec<Message>,
    ) -> Result<(f64, ModelEdit), Error> {
        let call = HookCall {
            phase,
            model,
            stats,
            effect,
            variance,
        };
        let reply = self
            .hooks
            .as_deref_mut()
            .expect("hook was requested")
            .call(call)?;
        let Some(reply) = reply else {
            return Ok((
                default_hook::<P>(self.params, call, log)?,
                ModelEdit::default(),
            ));
        };
        let Some(replacement) = reply.model else {
            return Ok((reply.variance, ModelEdit::default()));
        };
        let edit = adopt_model(model, *replacement, effect)?;
        if edit.others {
            self.kept.fill(None);
        }
        if edit.prior {
            self.prior.log_prior_weights = ser::log_prior_weights(&model.pi.data);
        }
        Ok((reply.variance, edit))
    }

    /// Drops every kept product and recomputes `er2` when a cycle's average replaced alpha and
    /// the lambda_bias guard still asks for another iteration, because no kept product is then
    /// the product of its effect's alpha. The fitted values stay those of the alpha before the
    /// average, as in R.
    pub(crate) fn settle_average<P: OracleProfile>(
        &mut self,
        model: &Model,
        averaged: bool,
        er2: f64,
        passes: &mut Passes,
    ) -> f64 {
        if averaged {
            self.kept.iter_mut().for_each(|k| *k = None);
            self.methods.er2::<P>(model, &self.kept, passes)
        } else {
            er2
        }
    }

    /// The product of effect `l`'s posterior mean with the predictor.
    fn multiply_effect<P: OracleProfile>(
        &self,
        model: &Model,
        l: usize,
        passes: &mut Passes,
    ) -> Vec<f64> {
        passes.computed += 1;
        self.methods.multiply::<P>(&effect_mean(model, l))
    }

    /// `compute_residuals(data, params, model, l)`, from the kept product of effect `l`, if there
    /// is one.
    fn compute_residuals<P: OracleProfile>(
        &mut self,
        model: &Model,
        l: usize,
        passes: &mut Passes,
    ) -> PartialFit<D::Raw> {
        let old = match self.kept[l].take() {
            Some(kept) => {
                debug_assert!(
                    same_bits(&self.methods.multiply::<P>(&effect_mean(model, l)), &kept),
                    "the kept product of effect {l} differs from a direct one"
                );
                passes.reused += 1;
                kept
            }
            None => self.multiply_effect::<P>(model, l, passes),
        };
        let slot_weight = model.slot.as_ref().map(|slot| slot.weights[l]);
        let fitted_without_l: Vec<f64> = match slot_weight {
            Some(w) => model
                .fitted
                .iter()
                .zip(&old)
                .map(|(f, x)| f - w * x)
                .collect(),
            None => model.fitted.iter().zip(&old).map(|(f, x)| f - x).collect(),
        };
        let theta_fit = model.unmappable.ash().map(|a| &a.theta_fit[..]);
        let (residuals, raw) = self.methods.residuals::<P>(&fitted_without_l, theta_fit);
        PartialFit {
            fitted_without_l,
            residuals,
            raw,
            slot_weight,
        }
    }

    fn ser_input<'s>(&'s self, residuals: &'s [f64], sigma2: f64) -> SerInput<'s> {
        SerInput {
            residuals,
            predictor_weights: self.methods.predictor_weights(),
            residual_variance: sigma2,
            log_prior_weights: &self.prior.log_prior_weights,
            inflation: None,
        }
    }

    /// `compute_kl(data, params, model, l)` outside NIG. `product` is effect `l`'s new one.
    fn compute_kl<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        out: &SerOutput,
        raw: &D::Raw,
        product: &[f64],
        log: &mut Vec<Message>,
    ) -> f64 {
        let (kl, warning) = self.methods.kl::<P>(input, out, raw, product);
        log.extend(warning.map(Message::r_warning));
        kl
    }

    /// `update_fitted_values(data, params, model, l)`. R multiplies `alpha[l, ] * mu[l, ]` by the
    /// predictor again there. `product` is that product, which effect `l`'s next update reuses
    /// when the data type keeps products.
    fn update_fitted_values<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        l: usize,
        partial: &PartialFit<D::Raw>,
        product: Vec<f64>,
    ) {
        let without_l = partial.fitted_without_l.iter().zip(&product);
        model.fitted = match partial.slot_weight {
            Some(w) => without_l.map(|(f, x)| f + w * x).collect(),
            None => without_l.map(|(f, x)| f + x).collect(),
        };
        self.methods.after_effect_update::<P>(model);
        if D::KEEPS_PRODUCTS {
            self.kept[l] = Some(product);
        }
    }

    /// [`Mode::update_effect`] with the caller's hooks around a regression at the prior variance
    /// the first hook returns. `workhorse_with_hooks` refuses hooks with NIG or a mismatch
    /// correction, and does not call them under a fixed mixture prior.
    fn update_effect_with_hooks<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        l: usize,
        mut partial: PartialFit<D::Raw>,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        let stats = self
            .methods
            .ser_statistics::<P>(&self.ser_input(&partial.residuals, model.sigma2));
        let v_init = model.v[l];
        let (v, before) = self.apply_hook::<P>(HookPhase::Pre, model, &stats, l, v_init, log)?;
        let out = ser::ser_at_v::<P>(
            &stats,
            &self.prior.log_prior_weights,
            v,
            PriorMethod::None,
            Vec::new(),
        );
        model.store_ser(l, &out);

        let mut product = self.multiply_effect::<P>(model, l, passes);
        let input = self.ser_input(&partial.residuals, model.sigma2);
        model.kl[l] = self.compute_kl::<P>(&input, &out, &partial.raw, &product, log);
        let (v, after) = self.apply_hook::<P>(HookPhase::Post, model, &stats, l, out.v, log)?;
        model.v[l] = v;
        if after.active {
            product = self.multiply_effect::<P>(model, l, passes);
        }
        // The hooks see the statistics already computed for this SER. Rebase the partial
        // fit only if another effect changed, retaining R's subtraction order otherwise.
        if before.others || after.others {
            partial.fitted_without_l = self
                .methods
                .multiply::<P>(&combined_effect::<P>(model, Some(l)));
            passes.computed += 1;
        }
        self.update_fitted_values::<P>(model, l, &partial, product);
        Ok(())
    }

    /// Runs either the NIG or Gaussian/mixture SER for effect `l`, returning `(out, nig_kl)`.
    fn run_ser<P: OracleProfile>(
        &self,
        model: &mut Model,
        l: usize,
        partial: &PartialFit<D::Raw>,
        input: &SerInput<'_>,
        mismatch: Option<&mut Mismatch>,
        log: &mut Vec<Message>,
    ) -> Result<(SerOutput, Option<f64>), Error> {
        let at = SerContext {
            model,
            l,
            fitted_without_l: &partial.fitted_without_l,
        };
        let mismatch_ref = self.methods.mismatch_ref();
        if let (Some(mismatch), Some(reference)) = (mismatch.as_deref(), &mismatch_ref) {
            mismatch.check_residuals(reference, model.sigma2)?;
        }
        let inflate = |m: &Mismatch| {
            let reference = mismatch_ref.as_ref()?;
            m.inflate::<P>(reference, input, &at)
        };
        if let Some(nig) = &self.nig {
            let (yy, reported) = self.methods.nig_yy::<P>(&at, &partial.raw);
            if model.v[l].is_nan() {
                // calculate_posterior_moments tests `V <= 0`.
                return Err(na_condition());
            }
            let tau = mismatch.as_deref().and_then(inflate);
            let ser_input = SerInput {
                inflation: tau.as_deref(),
                ..*input
            };
            let ser =
                nig::single_effect_regression::<P>(nig, &ser_input, yy, model.v[l], &model.pi.data);
            // loglik.ss records no Bayes factor attenuation under NIG.
            if let Some(mismatch) = mismatch {
                mismatch.keep(tau);
            }
            let state = model.nig.as_mut().expect("a NIG fit has its state");
            state.rv[l] = ser.rv;
            state.marginal_loglik[l] = ser.marginal_loglik;
            if reported {
                state.yy_residual = Some(yy);
            }
            return Ok((ser.out, Some(ser.kl)));
        }

        let inflation = mismatch.as_deref().and_then(inflate);
        let ser_input = SerInput {
            inflation: inflation.as_deref(),
            ..*input
        };
        let stats = self.methods.ser_statistics::<P>(&ser_input);
        let log_prior_weights = &self.prior.log_prior_weights;
        let ser = match &self.prior.kind {
            SerPriorKind::Mixture(mixture) => Ok(mixture::single_effect_regression::<P>(
                mixture,
                &stats,
                log_prior_weights,
            )),
            SerPriorKind::Scalar {
                method,
                check_null_threshold,
            } => ser::ser_from_statistics::<P>(
                &stats,
                log_prior_weights,
                model.v[l],
                *method,
                *check_null_threshold,
            ),
        };
        match ser {
            Ok(out) => {
                if let Some(mismatch) = mismatch {
                    let l_count = model.alpha.nrow();
                    mismatch.record(l, l_count, &ser_input, &self.prior, model.v[l], &out);
                    mismatch.keep(inflation);
                }
                Ok((out, None))
            }
            Err(missing) => {
                log.extend(missing.warnings.into_iter().map(Message::r_warning));
                Err(na_condition())
            }
        }
    }
}

impl<D: DataMethods> Mode for PlainMode<'_, '_, D> {
    type Methods = D;
    type ObjState = f64;

    fn methods(&self) -> &D {
        &self.methods
    }

    fn methods_mut(&mut self) -> &mut D {
        &mut self.methods
    }

    /// `single_effect_update(data, params, model, l)`: the residuals without effect `l`, its
    /// single-effect regression and KL divergence, then the fitted values with it back in. The
    /// product of `alpha[l, ] * mu[l, ]` is kept from this effect's update to its next one.
    fn update_effect<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        l: usize,
        mismatch: Option<&mut Mismatch>,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        let partial = self.compute_residuals::<P>(model, l, passes);
        if self.hooks.is_some() {
            return self.update_effect_with_hooks::<P>(model, l, partial, passes, log);
        }
        let input = self.ser_input(&partial.residuals, model.sigma2);
        let (mut out, nig_kl) = self.run_ser::<P>(model, l, &partial, &input, mismatch, log)?;
        log.extend(out.warnings.iter().copied().map(Message::r_warning));
        store_mixture_grid(&mut model.lbf_grid, l, &mut out, &self.prior)?;
        model.store_ser(l, &out);

        let product = self.multiply_effect::<P>(model, l, passes);
        model.kl[l] = match nig_kl {
            Some(kl) => kl,
            None => self.compute_kl::<P>(&input, &out, &partial.raw, &product, log),
        };
        model.v[l] = out.v;
        self.update_fitted_values::<P>(model, l, &partial, product);
        Ok(())
    }

    fn kept_product(&self, l: usize) -> Option<&[f64]> {
        self.kept[l].as_deref()
    }

    fn validate_prior(
        &self,
        params: &Params,
        model: &Model,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        self.methods.validate_prior(params, model, log)
    }

    fn objective<P: OracleProfile>(
        &mut self,
        model: &Model,
        mismatch: Option<&Mismatch>,
        passes: &mut Passes,
    ) -> (f64, f64) {
        let er2 = self.methods.er2::<P>(model, &self.kept, passes);
        let inflation = mismatch.and_then(Mismatch::inflation);
        let objective = match &self.nig {
            Some(nig) => nig::objective::<P>(
                nig,
                model.nig.as_ref().expect("a NIG fit has its state"),
                &model.alpha,
                &model.v,
                self.methods.predictor_weights(),
                er2,
                inflation,
            ),
            // compute_augmented_eloglik_ss sums over no values while the inflation is active.
            None => {
                let eloglik = match inflation {
                    Some(_) => -0.0,
                    None => self.methods.eloglik::<P>(model, er2),
                };
                elbo::objective::<P>(eloglik, &model.kl)
            }
        };
        (objective, er2)
    }

    fn update_variance<P: OracleProfile>(
        &mut self,
        params: &Params,
        model: &mut Model,
        averaged: bool,
        er2: f64,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        let er2 = self.settle_average::<P>(model, averaged, er2, passes);
        if let Some(ash) = self.ash {
            if params.estimate_residual_variance || self.methods.ash_updates_when_sigma2_fixed() {
                ash.update::<P, D>(&self.methods, params, model, passes, log)?;
            }
            return self.methods.after_ash_update::<P>(model);
        }
        self.methods.update_variance::<P>(params, model, er2, log)
    }

    fn after_sweeps<P: OracleProfile>(
        &mut self,
        params: &Params,
        model: &mut Model,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        if let Some(ash) = self.ash {
            return ash.final_pass::<P, D>(&self.methods, params, model, passes, log);
        }
        Ok(())
    }
}
