//! Credible-set refinement: for each credible set, refit with the set's prior weights at zero,
//! refit again from that fit with the original weights, and accept the best candidate while it
//! raises the objective.
//!
//! Derived from: susieR 4134b03 `R/refinement.R` (`block_coordinate_ascent`, `run_refine`),
//! `R/susie_utils.R` (`extract_prior_weights`, `reconstruct_full_weights`) and
//! `R/susie_get_functions.R` (`susie_get_objective`), outside the `verbose` lines.
//!
//! Two behaviours of 2.0.0 are kept as they are. `run_refine` receives the finalized fit, from
//! which `cleanup_model` has removed `null_weight`, so every candidate is fitted without a null
//! index: the null column becomes an ordinary variable, and an accepted candidate reports
//! `null_index` 0 and a PIP for that column. And a candidate is fitted with `track_fit` off, so
//! an accepted candidate carries no `trace`.
//!
//! Original work: running the candidates' IBSS loops side by side. Each candidate runs its two
//! loops on a worker thread unless mismatch initialization may sample a SER credible set.
//! Finalizations run on the calling thread in candidate order, so purity sampling consumes R's
//! stream in the same order as the reference loop.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::finalize::SusieFit;
use super::ibss::{FitContext, Fitted, Model, SerTrace, Sink};
use super::workhorse::{FitData, UnmappableSetup};
use crate::data::messages::na_condition;
use crate::data::params::{ModelInit, Params};
use crate::data::{Error, Message, Vector};
use crate::rmath::blas;
use crate::rmath::ops::which_max;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `block_coordinate_ascent`'s `max_iter` as `run_refine` passes it.
const MAX_STEPS: usize = 100;

/// The signed and relative objective changes in block coordinate ascent.
pub fn block_ascent_change(previous: f64, current: f64) -> (f64, f64) {
    let change = current - previous;
    (change, change.abs() / current.abs().max(1.0))
}

/// `susie_get_objective(fit)`: the last objective, with a warning when the objective ever fell
/// by more than 1e-6.
fn objective(fit: &SusieFit, log: &mut Vec<Message>) -> Result<f64, Error> {
    let mut decreasing = false;
    for pair in fit.elbo.windows(2) {
        let step = pair[1] - pair[0];
        if step.is_nan() {
            return Err(na_condition());
        }
        decreasing |= step < -1e-6;
    }
    if decreasing {
        log.push(Message::warning("Objective is decreasing"));
    }
    fit.elbo.last().copied().ok_or_else(na_condition)
}

/// `reconstruct_full_weights(weights, NULL)`: the weights over their sum.
fn normalized<P: OracleProfile>(weights: &Vector<'static>) -> Vector<'static> {
    let total = reduce::sum::<P>(&weights.data, false);
    weights.clone().map(|w| w / total)
}

/// One IBSS loop's result and what it reported.
struct Looped {
    result: Result<(Model, Fitted), Error>,
    log: Vec<Message>,
    trace: Vec<SerTrace>,
}

fn looped<P: OracleProfile, D: FitData>(data: &D, params: &Params, traced: bool) -> Looped {
    let mut log = Vec::new();
    let mut trace = Vec::new();
    let result = data.run::<P>(
        &UnmappableSetup::Plain(None),
        params,
        &mut Sink {
            rng: None,
            log: &mut log,
            trace: traced.then_some(&mut trace),
            passes: None,
        },
    );
    Looped { result, log, trace }
}

/// The two loops of one candidate, with the params each ran under. The second is absent when
/// the first failed.
struct Candidate {
    first_params: Params,
    first: Looped,
    second: Option<(Params, Looped)>,
}

fn first_params<P: OracleProfile>(base: &Params, zeroed: &Vector<'static>) -> Params {
    Params {
        prior_weights: normalized::<P>(zeroed),
        model_init: None,
        ..base.clone()
    }
}

fn second_params<P: OracleProfile>(
    base: &Params,
    original: &Vector<'static>,
    model: &Model,
) -> Params {
    Params {
        prior_weights: normalized::<P>(original),
        model_init: Some(ModelInit {
            alpha: model.alpha.clone(),
            mu: model.mu.clone(),
            mu2: model.mu2.clone(),
            v: None,
            sigma2: None,
            pi: None,
            ser_model: None,
            mismatch_init: None,
        }),
        ..base.clone()
    }
}

/// Step 1, a fit with the set's weights at zero and no initialization, then step 2, a fit with
/// the original weights started from step 1.
fn candidate<P: OracleProfile, D: FitData>(
    data: &D,
    base: &Params,
    zeroed: &Vector<'static>,
    original: &Vector<'static>,
    traced: bool,
) -> Candidate {
    let first_params = first_params::<P>(base, zeroed);
    let first = looped::<P, D>(data, &first_params, traced);
    let second = first.result.as_ref().ok().map(|(model, _)| {
        let params = second_params::<P>(base, original, model);
        let second = looped::<P, D>(data, &params, traced);
        (params, second)
    });
    Candidate {
        first_params,
        first,
        second,
    }
}

/// Every candidate's loops, in the order of `weights`, on up to as many worker threads as the
/// calling thread's kernel budget. The workers split that budget evenly, so the total never
/// exceeds it.
fn candidates<P: OracleProfile, D: FitData>(
    data: &D,
    base: &Params,
    weights: &[Vector<'static>],
    original: &Vector<'static>,
    traced: bool,
) -> Vec<Candidate> {
    let budget = blas::max_threads();
    let workers = budget.min(weights.len());
    if workers <= 1 {
        return weights
            .iter()
            .map(|zeroed| candidate::<P, D>(data, base, zeroed, original, traced))
            .collect();
    }
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, Candidate)> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    blas::with_thread_budget(budget / workers, || {
                        let mut mine = Vec::new();
                        loop {
                            let at = next.fetch_add(1, Ordering::Relaxed);
                            let Some(zeroed) = weights.get(at) else {
                                return mine;
                            };
                            mine.push((
                                at,
                                candidate::<P, D>(data, base, zeroed, original, traced),
                            ));
                        }
                    })
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| match handle.join() {
                Ok(mine) => mine,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    });
    done.sort_by_key(|(at, _)| *at);
    done.into_iter().map(|(_, c)| c).collect()
}

/// Reports one loop and finalizes it, as `susie_workhorse` does after its loop.
fn finalized<P: OracleProfile, D: FitData>(
    data: &D,
    params: &Params,
    looped: Looped,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    ctx.log.extend(looped.log);
    if let Some(trace) = ctx.trace.as_deref_mut() {
        trace.extend(looped.trace);
    }
    let (model, fitted) = looped.result?;
    data.finalize::<P>(params, model, fitted, ctx)
}

/// `cs_refine_step`: the best candidate when it beats `model` by more than `tol`, else `None`,
/// which is the step's `converged = TRUE`.
fn refine_step<P: OracleProfile, D: FitData>(
    model: &SusieFit,
    data: &D,
    base: &Params,
    original: &Vector<'static>,
    tol: f64,
    ctx: &mut FitContext<'_>,
) -> Result<Option<SusieFit>, Error> {
    // The loop over the sets stops at the first one that would leave no variable with weight.
    let mut weights = Vec::new();
    for set in model.credible_sets() {
        let mut zeroed = original.clone();
        for &j in &set.variables {
            zeroed.data.to_mut()[j] = 0.0;
        }
        if zeroed.data.iter().all(|&w| w == 0.0) {
            break;
        }
        weights.push(zeroed);
    }
    let traced = ctx.trace.is_some();
    let mut fits = Vec::with_capacity(weights.len());
    if model
        .mismatch
        .as_ref()
        .is_some_and(|m| m.mode.starts_with_ser(m.b.value()))
    {
        // Either fit may cold-start (R drops an uninformative model_init). The SER set and
        // the final fit's sets must draw before the next fit initializes.
        let mut serial = FitContext {
            rng: ctx.rng,
            log: ctx.log,
            trace: ctx.trace.as_deref_mut(),
            passes: None,
        };
        for zeroed in &weights {
            let first = first_params::<P>(base, zeroed);
            let (model, fitted) =
                data.run::<P>(&UnmappableSetup::Plain(None), &first, &mut serial.sink())?;
            let second = second_params::<P>(base, original, &model);
            data.finalize::<P>(&first, model, fitted, &mut serial)?;
            fits.push(super::workhorse::workhorse::<P, D>(
                data,
                &second,
                &mut serial,
            )?);
        }
    } else {
        for run in candidates::<P, D>(data, base, &weights, original, traced) {
            finalized::<P, D>(data, &run.first_params, run.first, ctx)?;
            let (params, second) = run.second.expect("the first loop succeeded");
            fits.push(finalized::<P, D>(data, &params, second, ctx)?);
        }
    }
    if fits.is_empty() {
        return Ok(None);
    }
    let mut elbos = Vec::with_capacity(fits.len());
    for fit in &fits {
        elbos.push(objective(fit, ctx.log)?);
    }
    let current = objective(model, ctx.log)?;
    if current.is_nan() || elbos.iter().any(|e| e.is_nan()) {
        return Err(na_condition());
    }
    let best = which_max(&elbos).expect("at least one candidate");
    Ok((elbos[best] - current > tol).then(|| fits.swap_remove(best)))
}

/// `run_refine(model, data, params)`: `block_coordinate_ascent` over [`refine_step`].
/// `validate_and_override_params` rejects `refine = TRUE` with any `unmappable_effects`, so
/// refinement always runs without unmappable effects.
pub(crate) fn run_refine<P: OracleProfile, D: FitData>(
    mut model: SusieFit,
    data: &D,
    params: &Params,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    debug_assert_eq!(
        params.unmappable_effects,
        crate::data::params::Unmappable::None
    );
    if params.model_init.is_some() {
        ctx.log.push(Message::hint(
            "The given model_init is not used in refinement.",
        ));
    }
    // extract_prior_weights(model): the fit holds no null_weight, so this is model$pi whole.
    let original = model.pi.clone();
    // Every candidate sets its own model_init, so the caller's is not carried into `base`.
    let base = Params {
        null_weight: None,
        verbose: false,
        track_fit: false,
        refine: false,
        model_init: None,
        ..params.clone()
    };

    let mut prev_elbo = objective(&model, ctx.log)?;
    let mut converged = false;
    for _ in 0..MAX_STEPS {
        let Some(accepted) =
            refine_step::<P, D>(&model, data, &base, &original, params.convergence.tol, ctx)?
        else {
            // The step returned the model it was given, whose objective R reads once more.
            objective(&model, ctx.log)?;
            converged = true;
            break;
        };
        let current_elbo = objective(&accepted, ctx.log)?;
        let (change, relative) = block_ascent_change(prev_elbo, current_elbo);
        if change < 0.0 {
            converged = true;
            break;
        }
        model = accepted;
        if relative < params.convergence.tol {
            converged = true;
            break;
        }
        prev_elbo = current_elbo;
    }
    model.converged = converged;
    if !converged {
        ctx.log.push(Message::warning(format!(
            "Block coordinate ascent did not converge in {MAX_STEPS} iterations"
        )));
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::which_max;

    #[test]
    fn refine_which_max_takes_the_first_of_tied_maxima() {
        assert_eq!(which_max(&[1.0, 3.0, 3.0, 2.0]), Some(1));
        assert_eq!(which_max(&[-2.0]), Some(0));
        assert_eq!(which_max(&[]), None);
    }
}
