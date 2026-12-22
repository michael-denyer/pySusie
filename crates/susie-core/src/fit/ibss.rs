//! Iterative Bayesian stepwise selection: `DataMethods`, `ibss_initialize`, `PlainMode`, `Mode`,
//! and the IBSS loop (`ibss_loop`).
//!
//! Derived from: susieR 4134b03 `R/iterative_bayesian_stepwise_selection.R`
//! (`ibss_initialize.default`, `ibss_fit`, `adjust_fitted_for_c_hat`),
//! `R/single_effect_regression.R` (`single_effect_update`, `single_effect_regression`),
//! `R/model_methods.R` (`initialize_matrices.default`) and `R/susie_utils.R`
//! (`expand_scaled_prior_variance`, `initialize_null_index`).
//!
//! Original work: the `DataMethods` trait, which stands for R's S3 dispatch on the data object,
//! the `Mode` trait, which gathers the steps where SuSiE-inf departs from the plain/ash loop,
//! and the reuse of each effect's product with the predictor.

mod plain;
pub(crate) use plain::PlainMode;

use super::converge::{Runtime, apply_lambda_guard, check_convergence};
use super::elbo;
use super::finalize::{self, MixtureFit};
use super::mismatch::{Mismatch, MismatchState, Reference};
use super::mixture::Mixture;
use super::prior::{MissingValue, PriorMethod};
use super::residual::update_model_variance;
use super::ser::{self, SerInput, SerOutput};
use super::track::{self, Snapshot};
use crate::data::messages::{r_double_str, stop, unsupported};
use crate::data::params::{self, Params};
use crate::data::{Error, Message};
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;

pub use super::entry::{
    FitContext, Passes, SerTrace, ibss_initialize, susie, susie_rss, susie_ss, susie_workhorse,
    susie_workhorse_ss,
};
pub(crate) use super::entry::{Sink, rss_workhorse};
pub(crate) use super::individual_methods::Individual;
pub use super::model::{Model, UnmappableState};
pub(crate) use super::model::{
    effect_mean, initialize, row, same_bits, set_row, slot_weighted, slot_weighted_by,
    slot_weighted_mean, start_effect,
};

/// What `single_effect_update` knows about the model when effect `l`'s SER runs.
pub(crate) struct SerContext<'m> {
    /// The model before the update of effect `l`.
    pub model: &'m Model,
    pub l: usize,
    /// The fitted values without effect `l`.
    pub fitted_without_l: &'m [f64],
    /// The fixed mixture prior, under which a data type hands its `compute_ser_statistics` to
    /// [`mixture::single_effect_regression`].
    pub mixture: Option<&'m Mixture<'m>>,
}

/// What the loop asks of a data type: R's S3 methods on the `data` object that
/// `single_effect_update`, `get_objective` and `ibss_fit` dispatch on.
pub(crate) trait DataMethods {
    /// What `compute_residuals` leaves for `compute_kl` besides the SER's residuals.
    type Raw;

    /// Whether an effect's product is kept from `update_fitted_values` for that effect's next
    /// `compute_residuals`, which multiplies the same vector.
    const KEEPS_PRODUCTS: bool;

    /// `data$n`.
    fn n(&self) -> f64;

    /// Transient mismatch reference for fits with `R_finite` or `R_mismatch`.
    fn mismatch_ref(&self) -> Option<Reference<'_>> {
        None
    }

    /// `model$predictor_weights`.
    fn predictor_weights(&self) -> &[f64];

    /// One coefficient vector's fitted values: `compute_Xb(X, b)` or `compute_Rv(data, b)`.
    fn multiply<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64>;

    /// The product `initialize_fitted`, `adjust_fitted_for_c_hat` and SuSiE-ash take:
    /// [`Self::multiply`], except for multi-panel data, whose effect updates multiply by the
    /// current mixture of the panels while these keep `compute_Rv` on the initial reference.
    fn reference_multiply<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        self.multiply::<P>(b)
    }

    /// What `update_fitted_values` leaves on the model besides the fitted values, after effect
    /// `l`'s update and before its slot weight moves.
    fn after_effect_update<P: OracleProfile>(&mut self, _model: &Model) {}

    /// The fields the data of a list of panels leaves on the model.
    fn take_mixture(&mut self) -> Option<MixtureFit> {
        None
    }

    /// `model$residuals` from the fitted values without effect l, less SuSiE-ash's fit of
    /// `theta` (`X_theta` or `XtX_theta`) when there is one.
    fn residuals<P: OracleProfile>(
        &self,
        fitted_without_l: &[f64],
        theta_fit: Option<&[f64]>,
    ) -> (Vec<f64>, Self::Raw);

    /// `get_nig_sufficient_stats(data, model)$yy` for effect `at.l`: the residual sum of squares
    /// without that effect, and whether the fit reports it as `yy_residual`.
    fn nig_yy<P: OracleProfile>(&self, _at: &SerContext<'_>, _raw: &Self::Raw) -> (f64, bool) {
        unreachable!("NIG is not supported for this data type")
    }

    /// `compute_kl`, and `dnorm`'s warning when it raised one. `product` is [`Self::multiply`] of
    /// the effect's new posterior mean.
    fn kl<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        out: &SerOutput,
        raw: &Self::Raw,
        product: &[f64],
    ) -> (f64, Option<&'static str>);

    /// `get_ER2(data, model)`. `kept[l]` is effect l's product when it is kept. Adds its own
    /// products to `passes`.
    fn er2<P: OracleProfile>(
        &self,
        model: &Model,
        kept: &[Option<Vec<f64>>],
        passes: &mut Passes,
    ) -> f64;

    /// `validate_prior(data, params, model)`, which `ibss_fit` runs after the effect updates.
    fn validate_prior(
        &self,
        _params: &Params,
        _model: &Model,
        _log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        Ok(())
    }

    /// `single_effect_regression(data, params, model, l)` up to `compute_kl`, once
    /// `compute_residuals` has run. The default is the SER of individual data and sufficient
    /// statistics, whose statistics come from the predictor weights and the input's inflation.
    /// `method` is not read under a fixed mixture prior.
    fn ser<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        v_init: f64,
        method: PriorMethod,
        check_null_threshold: f64,
        at: &SerContext<'_>,
    ) -> Result<SerOutput, MissingValue> {
        ser::ser_from_stats_or_mixture::<P>(
            &self.ser_statistics::<P>(input),
            input.log_prior_weights,
            v_init,
            method,
            check_null_threshold,
            at.mixture,
        )
    }

    fn ser_statistics<P: OracleProfile>(&self, input: &SerInput<'_>) -> ser::SerStats {
        ser::SerStats::of(input)
    }

    /// `Eloglik(data, model)`, given the value of `get_ER2(data, model)`.
    fn eloglik<P: OracleProfile>(&self, model: &Model, er2: f64) -> f64 {
        elbo::eloglik(self.n(), model.sigma2, er2)
    }

    /// Whether SuSiE-ash refits the unmappable effects even when `estimate_residual_variance` is
    /// false. Individual and single-panel SS data do; `ss_mixture` does not.
    fn ash_updates_when_sigma2_fixed(&self) -> bool {
        true
    }

    /// Post-step after SuSiE-ash's variance update (`ss_mixture` runs its omega M-step here).
    fn after_ash_update<P: OracleProfile>(&mut self, _model: &mut Model) -> Result<(), Error> {
        Ok(())
    }

    /// `update_model_variance(data, params, model)`, given the value of `get_ER2(data, model)`.
    fn update_variance<P: OracleProfile>(
        &mut self,
        params: &Params,
        model: &mut Model,
        er2: f64,
        _log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        model.sigma2 = update_model_variance(params, self.n(), er2, model.sigma2)?;
        Ok(())
    }
}

pub(crate) fn prior_method(method: params::PriorMethod) -> PriorMethod {
    match method {
        params::PriorMethod::Optim => PriorMethod::Optim,
        params::PriorMethod::Em => PriorMethod::Em,
        params::PriorMethod::Simple => PriorMethod::Simple,
        // A fixed mixture updates no prior variance, and its regression reads no method.
        params::PriorMethod::None | params::PriorMethod::FixedMixture => PriorMethod::None,
    }
}

/// What the single-effect regressions of one fit share: the log prior weights, the prior variance
/// method, the null threshold and a fixed mixture prior.
pub(crate) struct SerPrior<'a> {
    pub(crate) log_prior_weights: Vec<f64>,
    pub(crate) method: PriorMethod,
    pub(crate) check_null_threshold: f64,
    pub(crate) mixture: Option<Mixture<'a>>,
}

impl<'a> SerPrior<'a> {
    pub(crate) fn of<P: OracleProfile>(params: &'a Params, model: &Model) -> Self {
        SerPrior {
            log_prior_weights: ser::log_prior_weights(&model.pi.data),
            method: prior_method(params.prior.method()),
            check_null_threshold: params.check_null_threshold,
            mixture: Mixture::of::<P>(params),
        }
    }
}

/// Refuses a fixed-mixture SER whose posterior mean holds NaN (zero-variance column or infinite
/// grid point), storing the grid on `grids[l]`, of `model.lbf_grid`, otherwise. `grids` is empty
/// under a scalar prior, whose SER has no grid.
pub(super) fn store_mixture_grid(
    grids: &mut [Option<Mat>],
    l: usize,
    out: &mut SerOutput,
    mixture: Option<&Mixture<'_>>,
) -> Result<(), Error> {
    let Some(grid) = out.lbf_grid.take() else {
        return Ok(());
    };
    // The mixture path does not zero the statistics of a variable without variance, as
    // the scalar path does, so that variable's posterior mean is NaN. An infinite grid
    // point does the same to every variable. susieR then stops by accident on a missing
    // value, or with one iteration and a fixed residual variance returns a fit of NaN.
    if out.mu.iter().any(|m| m.is_nan()) {
        let finite = mixture.is_some_and(Mixture::is_finite);
        return Err(unsupported(if finite {
            "prior_variance_grid with a variable that has no variance (a constant \
             column, or the null column of null_weight)"
        } else {
            "prior_variance_grid with a point that is not finite"
        }));
    }
    grids[l] = Some(grid);
    Ok(())
}

/// `update_c_hat(data, model, l)` after effect `l`'s update: its new slot weight, and the fitted
/// values moved by the change in it. `adjust_fitted_for_c_hat` multiplies the
/// `alpha[l, ] * mu[l, ]` the update just multiplied, so a product the mode kept is reused.
fn adjust_fitted_for_c_hat<P: OracleProfile, D: DataMethods>(
    methods: &D,
    model: &mut Model,
    l: usize,
    kept: Option<&[f64]>,
    passes: &mut Passes,
) -> Result<(), Error> {
    let lbf = model.lbf[l];
    let Some(slot) = model.slot.as_mut() else {
        return Ok(());
    };
    let Some(delta) = slot.update_c_hat::<P>(l, lbf)? else {
        return Ok(());
    };
    let computed;
    let product = match kept {
        Some(kept) => {
            passes.reused += 1;
            kept
        }
        None => {
            passes.computed += 1;
            computed = methods.reference_multiply::<P>(&effect_mean(model, l));
            &computed
        }
    };
    for (f, x) in model.fitted.iter_mut().zip(product) {
        *f += delta * x;
    }
    Ok(())
}

/// R's error for `rep(x, times)` with a count it cannot use.
pub(crate) const INVALID_TIMES: &str = "invalid 'times' argument";

/// `params$max_iter` as the loop reads it. A missing or infinite count, or one at or below -2,
/// stops with the error of `rep(as.numeric(NA), params$max_iter + 1)`, which truncates a
/// fractional `times` and stops when it is at or below -1. A count in (-2, 0) is refused before
/// the fit, where susieR stops on `seq_len()` with an unrelated message.
fn max_iter_of(params: &Params) -> Result<f64, Error> {
    let max_iter = match params.max_iter {
        Some(m) if m.is_finite() && m + 1.0 > -1.0 => m,
        _ => return Err(stop(INVALID_TIMES)),
    };
    if max_iter < 0.0 {
        return Err(Error::Invalid(format!(
            "max_iter must not be negative, got {max_iter}"
        )));
    }
    Ok(max_iter)
}

/// The non-convergence report, which R raises twice: as a `warning_message()` and as an R
/// warning. It prints `max_iter` as given, not the number of iterations run.
pub(crate) fn not_converged(max_iter: f64, log: &mut Vec<Message>) {
    let text = format!(
        "IBSS algorithm did not converge in {} iterations!",
        r_double_str(max_iter)
    );
    log.push(Message::warning(&text));
    log.push(Message::r_warning(text));
}

/// What the loop hands to `ibss_finalize` besides the model.
pub(crate) struct Fitted {
    /// The objective after each iteration.
    pub elbo: Vec<f64>,
    /// The iterations run: `None` when `ibss_finalize` is called without `iter`, as R's
    /// `NA_integer_` default.
    pub niter: Option<usize>,
    /// The model before each iteration, with `track_fit`.
    pub snapshots: Vec<Snapshot>,
    /// `model$lambda_bias` when the loop ended, for the last snapshot.
    pub lambda_bias: Option<f64>,
    /// The mismatch fields of the model, under `R_finite` or `R_mismatch`.
    pub mismatch: Option<MismatchState>,
    /// What the data of a list of panels leaves on the model.
    pub mixture: Option<MixtureFit>,
}

/// The steps of the IBSS loop that differ between plain/SuSiE-ash and SuSiE-inf fits: an IBSS
/// mode. On a cold start that `initialize_R_mismatch` updates, the loop calls `update_effect`
/// once for effect 1 before the first iteration. Each iteration then calls `update_effect` and
/// `kept_product` for each effect the slot prior does not skip, then `validate_prior` and
/// `objective`, and, unless the fit converged, `update_variance`, which may read what `objective`
/// computed. After the last iteration come `after_sweeps`, the not-converged warning and `finish`.
pub(crate) trait Mode {
    type Methods: DataMethods;
    /// Per-iteration state carried explicitly from [`Self::objective`] to [`Self::update_variance`]
    /// (for [`PlainMode`], the computed `er2`; for [`InfMode`], `()`).
    type ObjState;

    /// The data object's methods, which the loop calls for its own steps.
    fn methods(&self) -> &Self::Methods;

    /// Mutable access to the data object's methods (for `take_mixture` after the loop).
    fn methods_mut(&mut self) -> &mut Self::Methods;

    /// `single_effect_update(data, params, model, l)`, which inflates `shat2` by the fit's
    /// mismatch correction, records its attenuation under a Gaussian prior without NIG, and
    /// leaves the inflation on the correction.
    fn update_effect<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        l: usize,
        mismatch: Option<&mut Mismatch>,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error>;

    /// The product of `alpha[l, ] * mu[l, ]` with the predictor that effect `l`'s last update
    /// kept, if the mode keeps one.
    fn kept_product(&self, l: usize) -> Option<&[f64]>;

    /// `validate_prior(data, params, model)`, after the effect updates of an iteration.
    fn validate_prior(
        &self,
        params: &Params,
        model: &Model,
        log: &mut Vec<Message>,
    ) -> Result<(), Error>;

    /// `get_objective(data, params, model)` without the slot activity model's terms, paired with
    /// the state [`Self::update_variance`] needs if the iteration does not converge.
    fn objective<P: OracleProfile>(
        &mut self,
        model: &Model,
        mismatch: Option<&Mismatch>,
        passes: &mut Passes,
    ) -> (f64, Self::ObjState);

    /// `update_model_variance(data, params, model)` after an iteration that did not converge.
    /// `averaged` says that a cycle's average replaced alpha.
    fn update_variance<P: OracleProfile>(
        &mut self,
        params: &Params,
        model: &mut Model,
        averaged: bool,
        obj_state: Self::ObjState,
        passes: &mut Passes,
        log: &mut Vec<Message>,
    ) -> Result<(), Error>;

    /// After the last iteration, before the loop warns that it did not converge.
    fn after_sweeps<P: OracleProfile>(
        &mut self,
        _params: &Params,
        _model: &mut Model,
        _passes: &mut Passes,
        _log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        Ok(())
    }

    /// After that warning, before null effects are trimmed.
    fn finish(&self, _model: &Model) -> Result<(), Error> {
        Ok(())
    }
}

/// One iteration's callbacks for [`drive_ibss_loop`], isolating the outer IBSS control flow
/// (`max_iter`, convergence check, cycle averaging, lambda guard, non-convergence warning) so
/// both production fits and formal control-flow replays execute the exact same driver.
pub(crate) trait IbssStepper {
    type ObjState;

    /// Runs one sweep and returns `(objective, lambda_bias_diff, obj_state)`.
    fn sweep<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        iter: usize,
        log: &mut Vec<Message>,
    ) -> Result<(f64, Option<f64>, Self::ObjState), Error>;

    /// Runs after a non-converged iteration (`update_model_variance`).
    fn after_non_converged<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        averaged: bool,
        obj_state: Self::ObjState,
        log: &mut Vec<Message>,
    ) -> Result<(), Error>;

    /// Runs after the loop exits and before the non-convergence check (`after_sweeps`).
    fn after_loop<P: OracleProfile>(
        &mut self,
        _model: &mut Model,
        _log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        Ok(())
    }

    /// Optional observer invoked right after convergence & runtime update (used by formal replay).
    #[cfg(test)]
    fn on_checked(&mut self, _iter: usize, _model: &Model, _runtime: &Runtime) {}
}

/// Outer IBSS control driver: runs up to `max_iter as usize` iterations, checks convergence and
/// the `lambda_bias` coordinate guard, updates `Runtime`, refreshes variance only on non-converged
/// iterations, and emits the non-convergence warning when the loop ends unconverged.
pub(crate) fn drive_ibss_loop<P: OracleProfile, S: IbssStepper>(
    stepper: &mut S,
    cfg: params::ConvergenceConfig,
    max_iter: f64,
    model: &mut Model,
    log: &mut Vec<Message>,
) -> Result<(Vec<f64>, usize), Error> {
    if max_iter < 1.0 {
        // seq_len() of a count below 1 is empty, so R warns and then finds no `iter`.
        not_converged(max_iter, log);
        return Err(stop("argument of length 0"));
    }
    let mut elbo = Vec::new();
    let mut niter = 0;
    let mut runtime = Runtime::new(&model.alpha);
    for iter in 1..=max_iter as usize {
        niter = iter;
        let (objective, lambda_bias_diff, obj_state) = stepper.sweep::<P>(model, iter, log)?;
        elbo.push(objective);
        let averaged = check_convergence::<P>(cfg, model, &mut runtime, objective, iter, log)?;
        // The coordinate guard of check_convergence.default: a change in lambda_bias above tol
        // must be consumed by one more iteration.
        apply_lambda_guard(cfg, model, lambda_bias_diff)?;
        runtime.prev_elbo = objective;
        runtime.prev_alpha = model.alpha.clone();
        #[cfg(test)]
        stepper.on_checked(iter, model, &runtime);
        if model.converged {
            break;
        }
        stepper.after_non_converged::<P>(model, averaged, obj_state, log)?;
    }
    stepper.after_loop::<P>(model, log)?;
    if !model.converged {
        not_converged(max_iter, log);
    }
    Ok((elbo, niter))
}

struct ModeStepper<'a, M> {
    mode: M,
    params: &'a Params,
    mismatch: Option<Mismatch>,
    passes: Passes,
    snapshots: Vec<Snapshot>,
    trace: Option<&'a mut Vec<SerTrace>>,
}

impl<M: Mode> IbssStepper for ModeStepper<'_, M> {
    type ObjState = M::ObjState;

    fn sweep<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        iter: usize,
        log: &mut Vec<Message>,
    ) -> Result<(f64, Option<f64>, Self::ObjState), Error> {
        if self.params.track_fit {
            let lambda_bias = self.mismatch.as_ref().and_then(Mismatch::lambda_bias);
            self.snapshots
                .push(track::snapshot::<P>(model, Some(iter - 1), lambda_bias));
        }
        for l in 0..model.alpha.nrow() {
            if let Some(slot) = &model.slot
                && slot.skips(l)?
            {
                continue;
            }
            self.mode.update_effect::<P>(
                model,
                l,
                self.mismatch.as_mut(),
                &mut self.passes,
                log,
            )?;
            if let Some(trace) = self.trace.as_deref_mut() {
                trace.push(ser_trace(model, iter as u32, l));
            }
            adjust_fitted_for_c_hat::<P, _>(
                self.mode.methods(),
                model,
                l,
                self.mode.kept_product(l),
                &mut self.passes,
            )?;
        }
        if let Some(slot) = model.slot.as_mut() {
            slot.end_of_sweep::<P>(log);
        }
        if let (Some(mismatch), Some(reference)) =
            (self.mismatch.as_mut(), self.mode.methods().mismatch_ref())
        {
            mismatch.end_of_sweep::<P>(&reference, self.params, model)?;
        }
        self.mode.validate_prior(self.params, model, log)?;

        let (objective, obj_state) = objective_with_slots::<P, _>(
            &mut self.mode,
            model,
            self.mismatch.as_ref(),
            &mut self.passes,
        )?;
        let lambda_bias_diff = self.mismatch.as_ref().and_then(Mismatch::lambda_bias_diff);
        Ok((objective, lambda_bias_diff, obj_state))
    }

    fn after_non_converged<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        averaged: bool,
        obj_state: Self::ObjState,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        self.mode.update_variance::<P>(
            self.params,
            model,
            averaged,
            obj_state,
            &mut self.passes,
            log,
        )
    }

    fn after_loop<P: OracleProfile>(
        &mut self,
        model: &mut Model,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        self.mode
            .after_sweeps::<P>(self.params, model, &mut self.passes, log)
    }
}

/// The trace record of effect `l` (0-based) after its update in iteration `iter`.
fn ser_trace(model: &Model, iter: u32, l: usize) -> SerTrace {
    SerTrace {
        iter,
        l: l as u32 + 1,
        alpha: row(&model.alpha, l),
        mu: row(&model.mu, l),
        mu2: row(&model.mu2, l),
        v: model.v[l],
        lbf: model.lbf[l],
        kl: model.kl[l],
        sigma2: model.sigma2,
    }
}

/// Initialize the one-effect correction on a cold start, before the first sweep.
pub(crate) fn initialize_mismatch<P: OracleProfile, M: Mode>(
    mode: &mut M,
    params: &Params,
    model: &mut Model,
    ctx: &mut Sink<'_>,
) -> Result<(Option<Mismatch>, Passes), Error> {
    let mut mismatch = mode
        .methods()
        .mismatch_ref()
        .map(|reference| Mismatch::new(&reference));
    // susieR's recompute_fitted_weighted multiplies once more than initialize_fitted, and the
    // count is susieR's.
    let mut passes = Passes {
        computed: 1 + usize::from(model.slot.is_some()),
        reused: 0,
    };

    // initialize_R_mismatch: one update of effect 1 before the first iteration of a cold start.
    if !model.warm_start
        && let Some(start) = mismatch.as_mut()
        && mode
            .methods()
            .mismatch_ref()
            .is_some_and(|r| start.init_update(&r, params, model))
    {
        mode.update_effect::<P>(model, 0, Some(&mut *start), &mut passes, ctx.log)?;
        if let Some(trace) = ctx.trace.as_deref_mut() {
            trace.push(ser_trace(model, 0, 0));
        }
        if let Some(reference) = mode.methods().mismatch_ref() {
            start.after_init_update::<P>(&reference, params, model, ctx)?;
        }
    }
    Ok((mismatch, passes))
}

pub(crate) fn objective_with_slots<P: OracleProfile, M: Mode>(
    mode: &mut M,
    model: &Model,
    mismatch: Option<&Mismatch>,
    passes: &mut Passes,
) -> Result<(f64, M::ObjState), Error> {
    let (objective, obj_state) = mode.objective::<P>(model, mismatch, passes);
    let objective = elbo::finite(match &model.slot {
        Some(slot) => objective + slot.elbo::<P>(),
        None => objective,
    })?;
    Ok((objective, obj_state))
}

/// Iterate until convergence or `max_iter`, then trim null effects.
pub(crate) fn ibss_loop<P: OracleProfile, M: Mode>(
    mut mode: M,
    params: &Params,
    model: &mut Model,
    ctx: &mut Sink<'_>,
) -> Result<Fitted, Error> {
    let (mismatch, passes) = initialize_mismatch::<P, _>(&mut mode, params, model, ctx)?;
    let max_iter = max_iter_of(params)?;
    let mut stepper = ModeStepper {
        mode,
        params,
        mismatch,
        passes,
        snapshots: Vec::new(),
        trace: ctx.trace.as_deref_mut(),
    };
    let (elbo, niter) =
        drive_ibss_loop::<P, _>(&mut stepper, params.convergence, max_iter, model, ctx.log)?;
    let ModeStepper {
        mut mode,
        mismatch,
        passes,
        snapshots,
        ..
    } = stepper;
    mode.finish(model)?;
    // For NIG the prior variance is reported on the scale of each effect's residual variance.
    if let Some(state) = &model.nig {
        for (v, rv) in model.v.iter_mut().zip(&state.rv) {
            *v *= rv;
        }
    }
    finalize::trim_null_effects(params, model);
    if let Some(out) = ctx.passes.as_deref_mut() {
        *out = passes;
    }
    Ok(Fitted {
        elbo,
        niter: Some(niter),
        snapshots,
        lambda_bias: mismatch.as_ref().and_then(Mismatch::lambda_bias),
        mismatch: mismatch.map(Mismatch::take),
        mixture: mode.methods_mut().take_mixture(),
    })
}
