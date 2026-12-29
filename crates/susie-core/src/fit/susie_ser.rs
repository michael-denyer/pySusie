//! Standalone single-effect regression from marginal summary statistics: `susie_ser()`.
//!
//! Derived from: susieR 4134b03 `R/susie_ser.R` (`susie_ser`, `prepare_ser_summary`,
//! `initialize_ser_model`, `name_ser_output`) and `R/susie_constructors.R`
//! (`normalize_summary_stats_input`, `apply_pve_adjustment`,
//! `summary_stats_working_quantities`).

use std::borrow::Cow;

use super::finalize::{self, FittedField, SerFit, SusieFit, UnmappableFit};
use super::ibss::FitContext;
use super::ser::{self, SerStats};
use crate::data::messages::{Class, Error, Message, na_condition, stop, warn_sqrt};
use crate::data::params::{PriorMethod, ZMethod};
pub use crate::data::params::{SerOptions, SerPriorMethod};
use crate::data::robj::{Given, RNum, RScalar, Vector};
use crate::data::rss::{
    NormalizedSummaryStats, apply_pve_adjustment, normalize_summary_stats_input,
};
use crate::data::weights::{normalize_null_weight, normalize_prior_weights};
use crate::post::attainable::cs_attainable;
use crate::post::cs::CsOptions;
use crate::post::pip::susie_get_pip;
use crate::post::{CredibleSets, Messages};
use crate::rmath::NA_REAL;
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;

const SER_NO_LD_HINT: &str = "susie_ser() uses a one-effect credible-set model as in Maller et \
    al. 2012. Without an LD reference, susie_ser() screens diffuse posteriors by entropy and \
    constructs credible sets at the requested coverage using the full posterior. Set coverage = \
    NULL to skip CS construction and silence this hint, or call susie_get_cs(fit, Xcorr = R, ...) \
    afterward to apply a purity filter.";

/// Summary-statistic inputs of `susie_ser()`. Provide either `z`, or both `bhat` and `shat`.
#[derive(Clone, Debug, Default)]
pub struct SerDataInput<'a> {
    pub z: Option<Given<Vector<'a>>>,
    pub bhat: Option<Given<Vector<'a>>>,
    pub shat: Option<Given<Vector<'a>>>,
    pub n: Option<RScalar>,
    pub var_y: Option<RScalar>,
}

impl From<SerPriorMethod> for PriorMethod {
    fn from(method: SerPriorMethod) -> Self {
        match method {
            SerPriorMethod::Optim => Self::Optim,
            SerPriorMethod::Simple => Self::Simple,
        }
    }
}

/// `summary_stats_working_quantities()`'s output: what the regression runs on.
struct WorkingQuantities {
    betahat: Vec<f64>,
    shat2: Vec<f64>,
    sigma2: f64,
    v_init: f64,
    scale_factors: Vector<'static>,
}

/// `prepare_ser_summary()`'s output.
struct PreparedSer {
    working: WorkingQuantities,
    /// The z-scores before the PVE adjustment.
    z: Vector<'static>,
    pve_adjustment: Option<Vector<'static>>,
    /// `summary_input$variable_names`: `names(z)` or `names(bhat)`.
    variable_names: Option<Vec<String>>,
}

fn check_positive_scalar(value: &RScalar, message: &str) -> Result<f64, Error> {
    let v = value.or_nan();
    if !v.is_finite() || v <= 0.0 {
        return Err(stop(message));
    }
    Ok(v)
}

fn check_nonnegative_scalar(value: &RScalar, message: &str) -> Result<f64, Error> {
    let v = value.or_nan();
    if !v.is_finite() || v < 0.0 {
        return Err(stop(message));
    }
    Ok(v)
}

/// `summary_stats_working_quantities()` for a sample size above 1, on the adjusted z-scores.
fn working_quantities_with_n(
    z: &[f64],
    n: f64,
    shat: Option<&[f64]>,
    var_y: Option<f64>,
    pve_adjustment: &Vector<'static>,
    scaled_prior_variance: f64,
    log: &mut Vec<Message>,
) -> WorkingQuantities {
    let p = z.len();
    let nm1 = n - 1.0;
    let yty = nm1 * var_y.unwrap_or(1.0);
    let y_var = yty / nm1;
    let (betahat, scale_factors) = if let (Some(shat), Some(vy)) = (shat, var_y) {
        let adj = &pve_adjustment.data;
        let xtx_diag: Vec<f64> = adj
            .iter()
            .zip(shat)
            .map(|(&a, &s)| (vy * a) / (s * s))
            .collect();
        warn_sqrt(adj.iter().copied(), log);
        let xty: Vec<f64> = z
            .iter()
            .zip(adj.iter())
            .zip(shat)
            .map(|((&z, &a), &s)| ((z * a.sqrt()) * vy) / s)
            .collect();
        let scale_sq: Vec<f64> = xtx_diag.iter().map(|&d| d / nm1).collect();
        warn_sqrt(scale_sq.iter().copied(), log);
        let scale_factors: Vec<f64> = scale_sq.iter().map(|&d| d.sqrt()).collect();
        let betahat = xty
            .iter()
            .zip(&scale_factors)
            .map(|(&xy, &sf)| (1.0 / nm1) * (xy / sf))
            .collect();
        // R's return(list(..., Xty = z * sqrt(pve_adjustment) * var_y / shat, ...))
        // evaluates sqrt(pve_adjustment) a second time.
        warn_sqrt(adj.iter().copied(), log);
        let scale_factors = Vector {
            data: Cow::Owned(scale_factors),
            names: pve_adjustment.names.clone(),
        };
        (betahat, scale_factors)
    } else {
        let root = nm1.sqrt();
        let betahat = z.iter().map(|&z| (1.0 / nm1) * (root * z)).collect();
        (betahat, Vector::new(vec![1.0; p]))
    };
    WorkingQuantities {
        betahat,
        shat2: vec![y_var / nm1; p],
        sigma2: y_var,
        v_init: scaled_prior_variance * y_var,
        scale_factors,
    }
}

/// `prepare_ser_summary(z, bhat, shat, n, var_y, prior_variance, scaled_prior_variance)`.
fn prepare_ser_summary(
    input: SerDataInput<'_>,
    prior_variance: &RScalar,
    scaled_prior_variance: &RScalar,
    log: &mut Vec<Message>,
) -> Result<PreparedSer, Error> {
    let n = match &input.n {
        Some(n) => {
            let v = n.or_nan();
            if !v.is_finite() || v <= 1.0 {
                return Err(stop("n must be a single number greater than 1."));
            }
            Some(v)
        }
        None => None,
    };
    let var_y = match &input.var_y {
        Some(vy) => Some(check_positive_scalar(
            vy,
            "var_y must be a single positive finite numeric.",
        )?),
        None => None,
    };
    let prior_variance = check_positive_scalar(
        prior_variance,
        "prior_variance must be a single positive finite numeric.",
    )?;
    let scaled_prior_variance = check_positive_scalar(
        scaled_prior_variance,
        "scaled_prior_variance must be a single positive finite numeric.",
    )?;

    // normalize_summary_stats_input(z = z, bhat = bhat, shat = shat)
    let (z_in, z_numeric) = match input.z {
        Some(Given { value, storage }) => (Some(value.into_owned()), storage.is_numeric()),
        None => (None, true),
    };
    let NormalizedSummaryStats {
        z,
        bhat: bhat_data,
        shat: shat_data,
        variable_names,
    } = normalize_summary_stats_input(z_in, z_numeric, input.bhat, input.shat)?;
    let (mut z_data, z_names) = (z.data.into_owned(), z.names);
    if let (Some(bhat), Some(shat)) = (bhat_data, &shat_data)
        && (bhat.iter().any(|v| !v.is_finite()) || shat.iter().any(|v| !v.is_finite()))
    {
        return Err(stop("bhat and shat must be finite."));
    }
    if z_data.iter().any(|v| v.is_infinite()) {
        return Err(stop("z contains infinite values."));
    }
    for v in &mut z_data {
        if v.is_nan() {
            *v = 0.0;
        }
    }

    let z = Vector {
        data: Cow::Owned(z_data),
        names: z_names,
    };
    let (working, pve_adjustment) = match n {
        None => {
            let p = z.len();
            let working = WorkingQuantities {
                betahat: z.data.to_vec(),
                shat2: vec![1.0; p],
                sigma2: 1.0,
                v_init: prior_variance,
                scale_factors: Vector::new(vec![1.0; p]),
            };
            (working, None)
        }
        Some(n) => {
            let pve = apply_pve_adjustment(z.clone(), Some(RNum::Dbl(n)), ZMethod::Wald, log)?;
            let adjustment = Vector {
                data: Cow::Owned(
                    pve.adjustment
                        .expect("n > 1 always yields a PVE adjustment"),
                ),
                names: z.names.clone(),
            };
            let working = working_quantities_with_n(
                &pve.z.data,
                n,
                shat_data.as_deref(),
                var_y,
                &adjustment,
                scaled_prior_variance,
                log,
            );
            (working, Some(adjustment))
        }
    };

    Ok(PreparedSer {
        working,
        z,
        pve_adjustment,
        variable_names,
    })
}

/// `name_ser_output(model, variable_names)`: names the per-variable vectors, unless the input
/// has no name for any variable.
fn name_ser_output(fit: &mut SusieFit, variable_names: Option<Vec<String>>, add_null: bool) {
    let Some(names) = variable_names
        .filter(|names| names.len() == fit.pip.len() && names.iter().any(|s| !s.is_empty()))
    else {
        return;
    };
    let mut all_names = names.clone();
    if add_null {
        all_names.push("null".to_owned());
    }
    fit.pi.names = Some(all_names.clone());
    if let Some(scale_factors) = &mut fit.x_column_scale_factors {
        scale_factors.names = Some(all_names.clone());
    }
    fit.pip.names = Some(names.clone());
    if let Some(z) = &mut fit.z {
        z.names = Some(names);
    }
    fit.variable_names = Some(all_names);
}

/// The credible sets `susie_ser()` builds without an LD reference, and its hint about them.
fn sets_without_ld<P: OracleProfile>(
    fit: &SusieFit,
    coverage: f64,
    ethres: Option<f64>,
    ctx: &mut FitContext<'_>,
) -> Result<CredibleSets, Error> {
    let mut raised = Messages::new();
    let sets = cs_attainable::<P>(
        &fit.view(),
        coverage,
        ethres,
        &CsOptions::default(),
        ctx.rng,
        &mut raised,
    )
    .map_err(finalize::post_error)?;
    // susie_ser wraps susie_get_cs_attainable in suppressMessages(), which suppresses
    // R message-class conditions (including warning_message()) while keeping R warnings.
    ctx.log
        .extend(raised.into_iter().filter(|m| m.class == Class::Warning));
    ctx.log.push(Message::hint(SER_NO_LD_HINT));
    Ok(sets)
}

/// `susie_ser(z, bhat, shat, n, var_y, ...)`: standalone one-effect regression from marginal
/// summary statistics, without an LD matrix.
pub fn susie_ser<P: OracleProfile>(
    input: SerDataInput<'_>,
    opts: &SerOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let PreparedSer {
        mut working,
        z,
        pve_adjustment,
        variable_names,
    } = prepare_ser_summary(
        input,
        &opts.prior_variance,
        &opts.scaled_prior_variance,
        ctx.log,
    )?;
    let p = working.betahat.len();

    let check_null_threshold = check_nonnegative_scalar(
        &opts.check_null_threshold,
        "check_null_threshold must be a single nonnegative finite numeric.",
    )?;
    let prior_tol = check_nonnegative_scalar(
        &opts.prior_tol,
        "prior_tol must be a single nonnegative finite numeric.",
    )?;
    let coverage = match &opts.coverage {
        Some(cov) => {
            let v = cov.or_nan();
            if !v.is_finite() || v <= 0.0 || v >= 1.0 {
                return Err(stop(
                    "coverage must be NULL or a single number between 0 and 1.",
                ));
            }
            Some(v)
        }
        None => None,
    };

    let nw = normalize_null_weight(opts.null_weight.or_nan(), opts.prior_weights.clone(), p)?;
    let add_null = nw.add_null();
    let p_tot = p + usize::from(add_null);
    let pi = normalize_prior_weights::<P>(nw.prior_weights, p_tot)?;

    if add_null {
        working.betahat.push(0.0);
        working.shat2.push(f64::INFINITY);
        working.scale_factors = working.scale_factors.push(1.0);
    }

    let log_pi = ser::log_prior_weights(&pi.data);
    let stats = SerStats {
        moments_betahat: working.betahat.clone(),
        betahat: working.betahat,
        shat2: working.shat2,
    };
    let regression = ser::ser_from_statistics::<P>(
        &stats,
        &log_pi,
        working.v_init,
        opts.estimate_prior_method.into(),
        check_null_threshold,
    );
    let warnings = match &regression {
        Ok(out) => &out.warnings,
        Err(missing) => &missing.warnings,
    };
    ctx.log
        .extend(warnings.iter().copied().map(Message::r_warning));
    let out = regression.map_err(|_| na_condition())?;

    let e_loglik = ser::gaussian_ser_posterior_e_loglik::<P>(
        &out.alpha,
        &out.mu,
        &out.mu2,
        &stats.betahat,
        &stats.shat2,
    );
    let v = vec![out.v];
    let row = |data| Mat::from_vec(1, p_tot, data).expect("1 by p_tot");
    let alpha = row(out.alpha);

    let null_col = add_null.then_some(p);
    let null_index = RNum::Int(if add_null {
        i32::try_from(p_tot).map_err(|_| Error::Invalid("p exceeds R's integer range".into()))?
    } else {
        0
    });

    let pip = susie_get_pip::<P>(
        alpha.as_ref(),
        Some(&v),
        null_col,
        None,
        false,
        prior_tol,
        None,
    )
    .map_err(finalize::post_error)?;

    let mut fit = SusieFit {
        alpha,
        mu: row(out.mu),
        mu2: row(out.mu2),
        v,
        kl: vec![-out.lbf_model + e_loglik],
        lbf: vec![out.lbf_model],
        lbf_variable: row(out.lbf_variable),
        sigma2: working.sigma2,
        pi,
        null_index,
        fitted_field: FittedField::None,
        converged: true,
        lbf_grid: None,
        slot: None,
        convergence_reason: None,
        elbo: vec![out.lbf_model],
        niter: Some(1),
        x_column_scale_factors: Some(working.scale_factors),
        intercept: NA_REAL,
        fitted: None,
        sets: None,
        pip: Vector::new(pip),
        z: Some(z),
        z_is_column: false,
        variable_names: None,
        trace: None,
        mismatch: None,
        nig: None,
        unmappable: UnmappableFit::None,
        mixture: None,
        panels: None,
        ser: Some(SerFit {
            null_weight: nw.null_weight,
            pve_adjustment,
        }),
    };

    name_ser_output(&mut fit, variable_names, add_null);
    if let Some(coverage) = coverage {
        fit.sets = Some(sets_without_ld::<P>(&fit, coverage, opts.ethres, ctx)?);
    }

    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::profile::Binary64 as Plain;
    use crate::rmath::rng::MersenneTwister;

    fn run(input: SerDataInput<'_>, opts: &SerOptions) -> (Result<SusieFit, Error>, Vec<Message>) {
        let mut rng = MersenneTwister::set_seed(1);
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        let res = susie_ser::<Plain>(input, opts, &mut ctx);
        (res, log)
    }

    #[test]
    fn ser_from_z_finds_the_signal_and_emits_the_no_ld_hint() {
        let z = vec![0.1, -0.2, 6.0, 0.3, -0.1];
        let input = SerDataInput {
            z: Some(Given::from(Vector::new(z))),
            ..SerDataInput::default()
        };
        let (res, log) = run(input, &SerOptions::default());
        let fit = res.unwrap();
        assert_eq!(fit.niter, Some(1));
        assert!(fit.converged);
        assert!(fit.intercept.is_nan());
        assert_eq!(fit.null_index, RNum::Int(0));
        assert!(fit.pip.data[2] > 0.99);
        assert_eq!(fit.credible_sets().len(), 1);
        assert_eq!(fit.credible_sets()[0].variables, vec![2]);
        assert_eq!(log, vec![Message::hint(SER_NO_LD_HINT)]);
    }

    #[test]
    fn ser_coverage_null_skips_sets_and_silences_hint() {
        let z = vec![0.1, -0.2, 6.0, 0.3, -0.1];
        let input = SerDataInput {
            z: Some(Given::from(Vector::new(z))),
            ..SerDataInput::default()
        };
        let opts = SerOptions {
            coverage: None,
            ..SerOptions::default()
        };
        let (res, log) = run(input, &opts);
        let fit = res.unwrap();
        assert!(fit.sets.is_none());
        assert!(log.is_empty());
    }

    #[test]
    fn ser_rejects_both_z_and_bhat() {
        let z = vec![1.0, 2.0];
        let input = SerDataInput {
            z: Some(Given::from(Vector::new(z.clone()))),
            bhat: Some(Given::from(Vector::new(z))),
            shat: Some(Given::from(Vector::new(vec![1.0]))),
            ..SerDataInput::default()
        };
        let (res, _) = run(input, &SerOptions::default());
        assert_eq!(
            res.unwrap_err(),
            Error::Stop(crate::data::messages::Z_AND_BHAT.into())
        );
    }

    #[test]
    fn ser_scale_factors_keeps_shat_and_empty_bhat_names() {
        let input = SerDataInput {
            bhat: Some(Given::from(Vector::new(vec![0.1, 6.0]))),
            shat: Some(Given::from(
                Vector::named(vec![1.0], vec!["se1".to_owned()]).unwrap(),
            )),
            n: Some(RScalar::Dbl(100.0)),
            var_y: Some(RScalar::Dbl(2.0)),
            ..SerDataInput::default()
        };
        let opts = SerOptions {
            null_weight: RScalar::Dbl(0.1),
            ..SerOptions::default()
        };
        let (res, _) = run(input, &opts);
        let fit = res.unwrap();
        assert_eq!(
            fit.x_column_scale_factors.as_ref().unwrap().names,
            Some(vec!["se1".to_owned(), "se1".to_owned(), String::new()])
        );

        let empty_bhat = SerDataInput {
            bhat: Some(Given::from(
                Vector::named(vec![0.1, 6.0], vec![String::new(), String::new()]).unwrap(),
            )),
            shat: Some(Given::from(Vector::new(vec![1.0, 1.0]))),
            n: Some(RScalar::Dbl(100.0)),
            var_y: Some(RScalar::Dbl(2.0)),
            ..SerDataInput::default()
        };
        let (res, _) = run(empty_bhat, &opts);
        let fit = res.unwrap();
        assert_eq!(
            fit.x_column_scale_factors.as_ref().unwrap().names,
            Some(vec![String::new(), String::new(), String::new()])
        );
    }
}
