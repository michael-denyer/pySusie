//! `susie_rss` with a list of reference panels: `R = list(R1, R2, ...)` or
//! `X = list(X1, X2, ...)`.
//!
//! Derived from: susieR 4134b03 `R/susie_constructors.R` (the multi-panel branch of
//! `summary_stats_constructor`, `ss_mixture_constructor`), `R/ss_mixture_methods.R` (every
//! method), `R/susie_rss_utils.R` (`pick_init_panel_via_subfits`, `muffle_ibss_nonconvergence`,
//! `form_weighted_reference`, `fit_multi_panel_two_stage`), `R/rss_mismatch.R`
//! (`resolve_R_finite`, `get_current_R_finite_B`, `compute_ser_ld_coherence`,
//! `get_R_mismatch_eigen` for `ss_mixture`) and `R/susie.R` (`susie_rss`).
//!
//! A list runs one single-panel fit per panel, and the panel whose fit has the largest final
//! ELBO starts the joint fit of the mixture `R(omega) = sum_k omega_k R_k`, whose weights move
//! once per IBSS iteration. With two panels or more that fit only gives `omega`: the result is a
//! single-panel fit on the reference the weights form. With one panel the joint fit is the
//! result.
//!
//! With SuSiE-ash the joint fit runs the ash methods of `ss` on `ss_mixture` data, which
//! inherits them: its residuals leave `theta` out, `update_model_variance.ss_mixture` refits the
//! unmappable effects only when the residual variance is estimated, on the initial reference,
//! and the final pass follows the loop. A list of factor matrices `X` stops by accident there.

mod constructor;
mod methods;

pub(crate) use methods::MixtureSs;

use std::borrow::Cow;

use constructor::ss_mixture_constructor;
use methods::{MixtureData, standardized};

use super::ash;
use super::finalize::{PanelFit, SusieFit};
use super::ibss::{FitContext, rss_workhorse, susie_rss};
use super::omega::{effective_b, form_x_meta};
use super::workhorse::{UnmappableSetup, workhorse_with};
use crate::data::finite_reference::resolve_r_finite_panels;
use crate::data::messages::{Error, Message, stop, unsupported};
use crate::data::params::{
    Convergence, Params, RFinite, RMismatch, ResidualMethod, RssOptions, Unmappable,
};
use crate::data::rss::{
    NumericPanel, Panel, Panels, Prelude, Reference, centered, joint_estimation_hint,
};
use crate::data::{Class, Dimnames, Matrix, RssInput};
use crate::post::purity::safe_cov2cor;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::ops::{pmax0, symmetrize, which_max};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// The report `muffle_ibss_nonconvergence` drops from the fits that only serve to estimate
/// omega.
const NOT_CONVERGED: &str = "IBSS algorithm did not converge";

/// The refusals of a list of panels, where susieR fails by accident or the port has not ported
/// the option (`oracle/probes/panel-combinations.R`, slice `panels-gaps`).
fn refuse(opts: &RssOptions, panels: &Panels<'_>, z: &[f64]) -> Result<(), Error> {
    let c = &opts.common;
    if c.estimate_residual_method == ResidualMethod::Nig {
        return Err(unsupported(
            "a list of panels with estimate_residual_method = \"NIG\" (susieR stops by accident \
             with \"replacement has length zero\")",
        ));
    }
    match c.unmappable_effects {
        Unmappable::None => {}
        Unmappable::Inf => {
            return Err(unsupported(
                "a list of panels with unmappable_effects = \"inf\" (susieR stops by accident in \
                 rowSums)",
            ));
        }
        Unmappable::Ash | Unmappable::AshFilterArchived => {
            if matches!(panels, Panels::X(_)) {
                return Err(unsupported(
                    "a list of X panels with unmappable_effects = \"ash\" (susieR stops by \
                     accident with \"requires numeric/complex matrix/vector arguments\")",
                ));
            }
        }
    }
    if let Panels::X(list) = panels {
        // lint-allow(iter-reductions): an integer count of rows.
        let rows: usize = list.iter().map(Matrix::nrow).sum();
        let p = list.first().map_or(0, Matrix::ncol);
        if rows < p {
            // susieR builds the reduced basis before the maf filter, the replacement of a
            // missing z and the null column, and then fails on the mismatch.
            let refusal = if opts.maf.is_some() {
                Some(
                    "a list of X panels with fewer rows in all than variables and a maf filter \
                     (susieR stops by accident with \"non-conformable arguments\")",
                )
            } else if c.null_weight != 0.0 {
                Some(
                    "a list of X panels with fewer rows in all than variables and null_weight \
                     (susieR stops by accident with \"non-conformable arguments\")",
                )
            } else if z.iter().any(|v| v.is_nan()) {
                Some(
                    "a list of X panels with fewer rows in all than variables and a missing \
                     z-score (susieR stops by accident with \"infinite or missing values in \
                     'x'\")",
                )
            } else {
                None
            };
            if let Some(option) = refusal.filter(|_| list.len() > 1) {
                return Err(unsupported(option));
            }
            // With one panel the reduced basis is read only by R_mismatch's decomposition.
            if list.len() == 1
                && opts.r_mismatch != RMismatch::None
                && (opts.maf.is_some() || c.null_weight != 0.0)
            {
                return Err(unsupported(
                    "a list of one X panel with fewer rows than variables, R_mismatch and a maf \
                     filter or null_weight (susieR stops by accident in cbind, or decomposes \
                     the panel before the filter)",
                ));
            }
        }
    }
    if c.verbose && panels.matrices().len() == 1 {
        return Err(unsupported(
            "a list of one panel with verbose = TRUE (susieR stops by accident with \
             \"non-numeric argument to mathematical function\")",
        ));
    }
    Ok(())
}

/// Whether a stop of a single-panel fit becomes NULL in `pick_init_panel_via_subfits`, which
/// catches every R error. A refusal or rejection of the port is not an R error and is raised.
fn caught<T>(result: Result<T, Error>) -> Result<Option<T>, Error> {
    match result {
        Ok(v) => Ok(Some(v)),
        Err(Error::Stop(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `muffle_ibss_nonconvergence`: drops the non-convergence report from what `log` gained since
/// `from`.
fn muffle_nonconvergence(log: &mut Vec<Message>, from: usize) {
    let mut gained = log.split_off(from);
    gained.retain(|m| !m.text.contains(NOT_CONVERGED));
    log.append(&mut gained);
}

/// `pick_init_panel_via_subfits`: one single-panel fit per panel, `None` where it stopped, and
/// the 0-based panel of the largest final ELBO.
fn single_panel_fits<P: OracleProfile>(
    prelude: &Prelude<'_>,
    panels: &Panels<'_>,
    b_list: Option<&[f64]>,
    opts: &RssOptions,
    ctx: &mut FitContext<'_>,
) -> Result<(Vec<Option<SusieFit>>, Option<usize>), Error> {
    let mut opts_k = opts.clone();
    let c = &mut opts_k.common;
    c.max_iter = Some(prelude.max_iter);
    c.model_init = None;
    c.s_init = None;
    c.verbose = false;
    let mut fits = Vec::new();
    for (k, panel) in panels.matrices().iter().enumerate() {
        opts_k.r_finite = b_list.map(|b| RFinite::B(vec![b[k]]));
        let input = RssInput {
            z: prelude.z_user.clone(),
            n: prelude.n.clone(),
            r: matches!(panels, Panels::R(_)).then(|| panel.clone().into()),
            x: matches!(panels, Panels::X(_)).then(|| panel.clone()),
            ..RssInput::default()
        };
        let built = caught(crate::data::summary_stats_constructor::<P>(
            input, &opts_k, ctx.log,
        ))?;
        let fit = match built {
            None => None,
            Some(built) => {
                let from = ctx.log.len();
                let fit = caught(rss_workhorse::<P>(built, ctx));
                muffle_nonconvergence(ctx.log, from);
                fit?
            }
        };
        fits.push(fit);
    }
    let elbos: Vec<f64> = fits
        .iter()
        .map(|f| {
            f.as_ref()
                .and_then(|f| f.elbo.last().copied())
                .unwrap_or(f64::NEG_INFINITY)
        })
        .collect();
    Ok((fits, which_max(&elbos)))
}

/// `form_weighted_reference(panels, panel_arg, omega)` on the caller's panels: the mixture of
/// the symmetrized `R` panels, or the stack of the standardized factor matrices, each panel of
/// positive weight scaled by it.
fn weighted_reference<P: OracleProfile>(
    panels: &Panels<'_>,
    omega: &[f64],
    log: &mut Vec<Message>,
) -> NumericPanel<'static> {
    let keep: Vec<usize> = (0..omega.len()).filter(|&k| omega[k] > 0.0).collect();
    match panels {
        Panels::R(list) => {
            let mut sum: Option<Vec<f64>> = None;
            for &k in &keep {
                let r = &list[k];
                let m = MatRef::new(r.nrow(), r.ncol(), r.data()).expect("square");
                let c = safe_cov2cor(symmetrize(m).as_ref(), log);
                let term: Vec<f64> = c.data().iter().map(|v| omega[k] * v).collect();
                sum = Some(match sum {
                    None => term,
                    Some(s) => s.iter().zip(&term).map(|(a, b)| a + b).collect(),
                });
            }
            let p = list[keep[0]].ncol();
            let mix = Mat::from_vec(p, p, sum.expect("a panel has weight")).expect("p by p");
            let r = symmetrize(mix.as_ref());
            // The first kept panel that has names, transposed by safe_cov2cor.
            let dimnames = keep
                .iter()
                .find_map(|&k| list[k].dimnames.as_ref())
                .map(Dimnames::transposed);
            Panel::R(Matrix::new(p, p, r.into_vec(), dimnames).expect("p by p"))
        }
        Panels::X(list) => {
            let std: Vec<Mat> = keep.iter().map(|&k| standardized::<P>(&list[k])).collect();
            let weights: Vec<f64> = keep.iter().map(|&k| omega[k]).collect();
            let meta = form_x_meta(&std, &weights);
            Panel::X(
                Matrix::new(meta.nrow(), meta.ncol(), meta.into_vec(), None).expect("rows by p"),
            )
        }
    }
}

/// What the multi-panel branch of `summary_stats_constructor` builds: the `ss_mixture` data and
/// params, and the single-panel fits.
struct Setup {
    data: MixtureData,
    params: Params,
    fits: Vec<Option<SusieFit>>,
}

/// The multi-panel branch of `summary_stats_constructor`: the stops on the list, the
/// single-panel fits, and the `ss_mixture` data they start.
fn setup<P: OracleProfile>(
    prelude: &Prelude<'_>,
    panels: &Panels<'_>,
    opts: &RssOptions,
    ctx: &mut FitContext<'_>,
) -> Result<Setup, Error> {
    let k = panels.matrices().len();
    let b_list = resolve_r_finite_panels(opts.r_finite.as_ref(), k, panels.x_rows())?;
    joint_estimation_hint(opts, ctx.log);

    if prelude.bhat.is_some() || prelude.shat.is_some() {
        return Err(stop(
            "Parameters 'bhat' and 'shat' are not supported in the multi-panel \
             summary-statistics path. Please provide z-scores directly.",
        ));
    }
    if prelude.var_y.is_some() {
        return Err(stop(
            "Parameter 'var_y' is not supported in the multi-panel path.",
        ));
    }
    // `is.null(n)`. ss_mixture_constructor() tests `is.numeric(n)` after the single-panel fits.
    if prelude.n.is_none() {
        return Err(stop("Sample size 'n' is required for multi-panel mode."));
    }
    // R checks each panel's type and then its shape, panel by panel.
    let centered_panels;
    let panels = match panels {
        Panels::R(list) => {
            for r in list {
                if !r.storage().is_numeric() {
                    return Err(stop("Each element of R list must be a numeric matrix."));
                }
                if r.nrow() != r.ncol() {
                    return Err(stop("Each element of R list must be square."));
                }
            }
            panels
        }
        Panels::X(list) => {
            if list.iter().any(|x| !x.storage().is_numeric()) {
                return Err(stop("Each element of X list must be a numeric matrix."));
            }
            centered_panels = Panels::X(
                list.iter()
                    .cloned()
                    .map(centered::<P>)
                    .collect::<Result<Vec<_>, Error>>()?,
            );
            &centered_panels
        }
    };
    let z_user: &[f64] = prelude.z_user.as_ref().map_or(&[], |z| &z.value.data);
    if opts.common.convergence_method == Convergence::Elbo {
        ctx.log.push(Message::hint(
            "Switching to PIP-based convergence: multi-panel mixture weight updates change \
             R(omega) each iteration, which prevents ELBO monotonicity.",
        ));
    }

    let (fits, best) = single_panel_fits::<P>(prelude, panels, b_list.as_deref(), opts, ctx)?;
    // An empty list reaches ss_mixture_constructor's stop on no panels.
    if best.is_none() && !fits.is_empty() {
        return Err(unsupported(
            "a list of panels whose single-panel fits all end with a NaN ELBO",
        ));
    }
    let (data, params) = ss_mixture_constructor::<P>(prelude, panels, b_list, best, opts, ctx.log)?;
    // susieR fails by accident on these only after its own stops in the constructor.
    refuse(opts, panels, z_user)?;
    Ok(Setup { data, params, fits })
}

/// `susie_workhorse` on the `ss_mixture` data, through the ash methods when the fit has them.
fn joint_fit<P: OracleProfile>(
    data: &MixtureData,
    params: &Params,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let unmappable = match params.unmappable_effects {
        u if u.is_ash() => {
            let cache = ash::AshCache::sufficient_stats(&data.rss.ss, ctx.log)?;
            UnmappableSetup::Ash(ash::sufficient_stats(&data.rss.ss, u, Cow::Owned(cache)))
        }
        _ => UnmappableSetup::None,
    };
    workhorse_with::<P, _>(data, &unmappable, params, ctx)
}

/// What `oracle/R/cases.R`'s `panel_stage1_case` returns: `susie_workhorse` on the `ss_mixture`
/// data that `susie_rss(..., init_only = TRUE)` builds from a list of panels. With two panels or
/// more `susie_rss` reads only its `omega_weights` and discards it.
pub fn susie_rss_panel_stage1<P: OracleProfile>(
    input: RssInput<'_>,
    opts: &RssOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let (prelude, reference) = crate::data::rss::prelude::<P>(input, opts, ctx.log)?;
    let Reference::List(panels) = reference else {
        return Err(Error::Invalid(
            "the joint fit needs R or X as a list of panels".to_string(),
        ));
    };
    let setup = setup::<P>(&prelude, &panels, opts, ctx)?;
    joint_fit::<P>(&setup.data, &setup.params, ctx)
}

/// `susie_rss(z, R = list(...), n, ...)` or with `X = list(...)`, after the shared start of
/// `summary_stats_constructor`.
pub(crate) fn susie_rss_panels<P: OracleProfile>(
    prelude: Prelude<'_>,
    caller: &Panels<'_>,
    opts: &RssOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let k = caller.matrices().len();
    let Setup { data, params, fits } = setup::<P>(&prelude, caller, opts, ctx)?;
    if k == 1 {
        let mut fit = joint_fit::<P>(&data, &params, ctx)?;
        fit.panels = Some(PanelFit {
            omega_weights: None,
            single_panel_fits: fits,
        });
        return Ok(fit);
    }

    // Stage 1: omega only, its warnings and messages dropped unless verbose.
    let verbose = params.verbose;
    let mut stage_log = Vec::new();
    let stage1 = {
        let mut stage_ctx = FitContext {
            rng: &mut *ctx.rng,
            log: &mut stage_log,
            trace: ctx.trace.as_deref_mut(),
            passes: ctx.passes.as_deref_mut(),
        };
        joint_fit::<P>(&data, &params, &mut stage_ctx)?
    };
    if verbose {
        muffle_nonconvergence(&mut stage_log, 0);
        ctx.log.extend(stage_log);
    }
    let omega = stage1
        .mixture
        .as_ref()
        .and_then(|m| m.omega.clone())
        .unwrap_or_else(|| data.omega_init.clone());
    let omega = pmax0(&omega);
    let total = reduce::sum::<P>(&omega, false);
    let omega: Vec<f64> = omega.iter().map(|w| w / total).collect();

    // Stage 2: a single-panel fit on the weighted reference, from the caller's arguments.
    let (r, x) = match weighted_reference::<P>(caller, &omega, ctx.log) {
        Panel::R(r) => (Some(r), None),
        Panel::X(x) => (None, Some(x)),
    };
    if verbose {
        let weights: Vec<String> = (0..k)
            .map(|i| format!("the weight of reference panel {} is {:.3}", i + 1, omega[i]))
            .collect();
        ctx.log.push(Message {
            class: Class::Message,
            text: format!("Multi-panel weights: {}.\n", weights.join("; ")),
        });
    }
    let mut opts2 = opts.clone();
    opts2.common.max_iter = Some(params.max_iter.expect("the constructor sets max_iter"));
    opts2.r_finite = match &opts.r_finite {
        None => None,
        Some(RFinite::False) => Some(RFinite::False),
        Some(given) => {
            let rows = caller.x_rows();
            let kk = match caller {
                Panels::X(_) => k,
                // resolve_R_finite without X sizes the list by R_finite, then rep_len to K.
                Panels::R(_) => match given {
                    RFinite::B(v) => v.len(),
                    _ => k,
                },
            };
            let b = resolve_r_finite_panels(Some(given), kk, rows)?.expect("a size is given");
            let b: Vec<f64> = (0..k).map(|i| b[i % b.len()]).collect();
            Some(RFinite::B(vec![effective_b::<P>(&omega, &b)]))
        }
    };
    let input = RssInput {
        z: prelude.z_user,
        n: prelude.n,
        r: r.map(Into::into),
        x,
        ..RssInput::default()
    };
    let mut fit = susie_rss::<P>(input, &opts2, ctx)?;
    fit.panels = Some(PanelFit {
        omega_weights: Some(omega),
        single_panel_fits: fits,
    });
    Ok(fit)
}

#[cfg(all(test, oracle_profile))]
mod tests {
    use super::super::ibss::{DataMethods, SerContext};
    use super::super::omega::{mixture_omega, optimize_omega};
    use super::super::ser::SerInput;
    use super::super::workhorse::FitData;
    use super::*;
    use crate::data::{RNum, Vector};
    use crate::rmath::profile::Host as P;

    /// A concave objective whose maximum on the simplex is `target`.
    fn bowl(target: &[f64]) -> impl FnMut(&[f64]) -> Result<f64, Error> + '_ {
        move |w| {
            let squares: Vec<f64> = w
                .iter()
                .zip(target)
                .map(|(a, b)| (a - b) * (a - b))
                .collect();
            Ok(-reduce::sum::<P>(&squares, false))
        }
    }

    /// susieR steps toward the vertex of highest objective, which does not move with omega, so
    /// each step stays on the line from the start to that vertex. The targets lie on that line.
    #[test]
    fn panels_omega_sums_to_one_after_every_step() {
        for (start, target) in [
            (vec![1.0, 0.0], vec![0.3, 0.7]),
            (vec![1.0 / 3.0; 3], vec![0.2, 0.6, 0.2]),
        ] {
            let k = target.len();
            let mut omega = start;
            for _ in 0..4 {
                let step = optimize_omega::<P>(bowl(&target), &omega).expect("a finite objective");
                let total = reduce::sum::<P>(&step.omega, false);
                assert!((total - 1.0).abs() < 1e-12, "{:?}", step.omega);
                assert!(step.omega.iter().all(|&w| w >= 0.0), "{:?}", step.omega);
                // get_mixture_omega rescales what the step leaves.
                omega = mixture_omega::<P>(&step.omega, k);
                let total = reduce::sum::<P>(&omega, false);
                assert!((total - 1.0).abs() <= 2.0 * f64::EPSILON, "{omega:?}");
            }
            let gaps: Vec<f64> = omega
                .iter()
                .zip(&target)
                .map(|(a, b)| (a - b).abs())
                .collect();
            let gap = reduce::sum::<P>(&gaps, false);
            assert!(gap < 1e-3, "{omega:?} against {target:?}");
        }
    }

    /// From the vertex of highest objective susieR's step goes nowhere, whatever the interior
    /// maximum.
    #[test]
    fn panels_omega_stays_at_the_best_vertex() {
        let start = vec![0.0, 1.0, 0.0];
        let step = optimize_omega::<P>(bowl(&[0.2, 0.5, 0.3]), &start).expect("a finite objective");
        assert_eq!(step.omega, start);
        assert!(step.converged);
    }

    #[test]
    fn panels_omega_falls_back_to_uniform_weights() {
        assert_eq!(mixture_omega::<P>(&[0.0, 0.0], 2), vec![0.5, 0.5]);
        assert_eq!(mixture_omega::<P>(&[f64::NAN, 1.0], 2), vec![0.5, 0.5]);
        assert_eq!(mixture_omega::<P>(&[-1.0, 3.0], 2), vec![0.0, 1.0]);
        assert_eq!(mixture_omega::<P>(&[1.0], 2), vec![0.5, 0.5]);
    }

    #[test]
    fn panels_r_finite_takes_one_size_or_one_per_panel() {
        let one = RFinite::B(vec![400.0]);
        assert_eq!(
            resolve_r_finite_panels(Some(&one), 3, None),
            Ok(Some(vec![400.0; 3]))
        );
        let two = RFinite::B(vec![1.0, 2.0]);
        assert!(resolve_r_finite_panels(Some(&two), 3, None).is_err());
        let rows = Some(vec![25, 20]);
        assert_eq!(
            resolve_r_finite_panels(Some(&RFinite::True), 2, rows),
            Ok(Some(vec![25.0, 20.0]))
        );
        assert!(resolve_r_finite_panels(Some(&RFinite::True), 2, None).is_err());
        assert_eq!(
            resolve_r_finite_panels(Some(&RFinite::False), 2, None),
            Ok(None)
        );
    }

    /// `compute_residuals.ss_mixture` computes the inflation only while `sigma2` exceeds machine
    /// epsilon, and otherwise leaves the last one on the model. The test drives
    /// `Mismatch::inflate` and `Mismatch::keep` directly: a fit reaches this branch with an
    /// inflation kept only when `sigma2` falls to epsilon partway through, which no corpus case
    /// does.
    #[test]
    fn panels_keep_the_last_inflation_at_a_sigma2_of_machine_epsilon() {
        const NV: usize = 8;
        let panel = |rho: f64| -> Vec<f64> {
            (0..NV * NV)
                .map(|k| rho.powi((k % NV).abs_diff(k / NV) as i32))
                .collect()
        };
        let (first, second) = (panel(0.5), panel(0.3));
        let z: Vec<f64> = (0..NV)
            .map(|j| 6.0 * 0.5f64.powi(j.abs_diff(2) as i32))
            .collect();
        let input = RssInput {
            z: Some(Vector::new(&z[..]).into()),
            r_list: Some(vec![
                Matrix::new(NV, NV, &first[..], None).expect("NV by NV"),
                Matrix::new(NV, NV, &second[..], None).expect("NV by NV"),
            ]),
            n: Some(RNum::Dbl(1000.0).into()),
            ..RssInput::default()
        };
        let opts = RssOptions {
            r_finite: Some(RFinite::B(vec![400.0, 250.0])),
            r_mismatch: RMismatch::Eb,
            ..RssOptions::default()
        };
        let mut rng = crate::rmath::rng::MersenneTwister::set_seed(1);
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        let (prelude, reference) =
            crate::data::rss::prelude::<P>(input, &opts, ctx.log).expect("the prelude");
        let Reference::List(panels) = reference else {
            panic!("expected a panel list")
        };
        let Setup { data, params, .. } =
            setup::<P>(&prelude, &panels, &opts, &mut ctx).expect("the ss_mixture data");
        let methods = data.methods::<P>();
        let reference = methods
            .mismatch_ref()
            .expect("R_finite builds the correction");
        let mut mismatch = crate::fit::mismatch::Mismatch::new(&reference);
        let model = crate::fit::ibss::initialize::<P, _>(
            &methods,
            data.var_y::<P>(),
            FitData::p(&data),
            &params,
            ctx.log,
        )
        .expect("the start");
        let at = SerContext {
            model: &model,
            l: 0,
            fitted_without_l: &model.fitted,
            mixture: None,
        };
        let log_prior = vec![-(NV as f64).ln(); NV];
        let input = |residual_variance| SerInput {
            residuals: &data.z,
            predictor_weights: &data.weights,
            residual_variance,
            log_prior_weights: &log_prior,
            inflation: None,
        };
        let eps = f64::EPSILON;
        assert_eq!(mismatch.inflate::<P>(&reference, &input(eps), &at), None);
        let last: Vec<f64> = (1..=NV).map(|j| 1.0 + j as f64 / 8.0).collect();
        mismatch.keep(Some(last.clone()));
        assert_eq!(
            mismatch.inflate::<P>(&reference, &input(eps), &at),
            Some(last.clone())
        );
        let computed = mismatch
            .inflate::<P>(&reference, &input(1.0), &at)
            .expect("an inflation at sigma2 = 1");
        assert_ne!(computed, last);
    }
}
