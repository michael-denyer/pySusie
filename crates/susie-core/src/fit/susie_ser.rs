//! Standalone single-effect regression from marginal summary statistics: `susie_ser()`.
//!
//! Derived from: susieR 4134b03 `R/susie_ser.R` (`susie_ser`, `prepare_ser_summary`,
//! `initialize_ser_model`, `name_ser_output`) and `R/susie_constructors.R`
//! (`normalize_summary_stats_input`, `apply_pve_adjustment`,
//! `summary_stats_working_quantities`).

use std::borrow::Cow;

use super::finalize::{self, FittedField, SerFit, SusieFit, UnmappableFit};
use super::ibss::FitContext;
use super::prior::PriorMethod;
use super::ser::{self, SerStats};
use crate::data::messages::{Class, Error, Message, na_condition, stop, warn_sqrt};
use crate::data::params::ZMethod;
pub use crate::data::params::{SerOptions, SerPriorMethod};
use crate::data::robj::{Given, RNum, RScalar, Vector};
use crate::data::rss::{
    NormalizedSummaryStats, apply_pve_adjustment, normalize_summary_stats_input,
};
use crate::data::weights::{normalize_null_weight, normalize_prior_weights};
use crate::post::Messages;
use crate::post::attainable::cs_attainable;
use crate::post::cs::CsOptions;
use crate::post::pip::susie_get_pip;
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

/// `prepare_ser_summary()`'s output.
struct PreparedSer {
    betahat: Vec<f64>,
    shat2: Vec<f64>,
    sigma2: f64,
    v_init: f64,
    scale_factors: Vector<'static>,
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

    let z_unadjusted = Vector {
        data: Cow::Owned(z_data),
        names: z_names,
    };
    let (z_work, pve_adjustment) = match n {
        Some(n) => {
            let pve =
                apply_pve_adjustment(z_unadjusted.clone(), Some(RNum::Dbl(n)), ZMethod::Wald, log)?;
            let adj = pve.adjustment.map(|data| Vector {
                data: Cow::Owned(data),
                names: z_unadjusted.names.clone(),
            });
            (pve.z, adj)
        }
        None => (z_unadjusted.clone(), None),
    };

    // summary_stats_working_quantities()
    let p = z_work.len();
    let (betahat, shat2, sigma2, v_init, scale_factors) = match n {
        None => (
            z_work.data.into_owned(),
            vec![1.0; p],
            1.0,
            prior_variance,
            Vector::new(vec![1.0; p]),
        ),
        Some(n) => {
            let nm1 = n - 1.0;
            let yty = nm1 * var_y.unwrap_or(1.0);
            let y_var = yty / nm1;
            let shat2 = vec![y_var / nm1; p];
            let v_init = scaled_prior_variance * y_var;
            if let (Some(shat), Some(vy)) = (shat_data, var_y) {
                let adj = &pve_adjustment
                    .as_ref()
                    .expect("n > 1 always yields a PVE adjustment")
                    .data;
                let xtx_diag: Vec<f64> = adj
                    .iter()
                    .zip(&shat)
                    .map(|(&a, &s)| (vy * a) / (s * s))
                    .collect();
                warn_sqrt(adj.iter().copied(), log);
                let xty: Vec<f64> = z_work
                    .data
                    .iter()
                    .zip(adj.iter())
                    .zip(&shat)
                    .map(|((&z, &a), &s)| ((z * a.sqrt()) * vy) / s)
                    .collect();
                let scale_sq: Vec<f64> = xtx_diag.iter().map(|&d| d / nm1).collect();
                warn_sqrt(scale_sq.iter().copied(), log);
                let scale_factors: Vec<f64> = scale_sq.iter().map(|&d| d.sqrt()).collect();
                let betahat: Vec<f64> = xty
                    .iter()
                    .zip(&scale_factors)
                    .map(|(&xy, &sf)| (1.0 / nm1) * (xy / sf))
                    .collect();
                // R's return(list(..., Xty = z * sqrt(pve_adjustment) * var_y / shat, ...))
                // evaluates sqrt(pve_adjustment) a second time.
                warn_sqrt(adj.iter().copied(), log);
                (
                    betahat,
                    shat2,
                    y_var,
                    v_init,
                    Vector {
                        data: Cow::Owned(scale_factors),
                        names: z_unadjusted.names.clone(),
                    },
                )
            } else {
                let root = nm1.sqrt();
                let betahat: Vec<f64> = z_work
                    .data
                    .iter()
                    .map(|&z| (1.0 / nm1) * (root * z))
                    .collect();
                (betahat, shat2, y_var, v_init, Vector::new(vec![1.0; p]))
            }
        }
    };

    Ok(PreparedSer {
        betahat,
        shat2,
        sigma2,
        v_init,
        scale_factors,
        z: z_unadjusted,
        pve_adjustment,
        variable_names,
    })
}

/// `susie_ser(z, bhat, shat, n, var_y, ...)`: standalone one-effect regression from marginal
/// summary statistics, without an LD matrix.
pub fn susie_ser<P: OracleProfile>(
    input: SerDataInput<'_>,
    opts: &SerOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let mut prepared = prepare_ser_summary(
        input,
        &opts.prior_variance,
        &opts.scaled_prior_variance,
        ctx.log,
    )?;
    let p = prepared.betahat.len();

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
    let mut pi = normalize_prior_weights::<P>(nw.prior_weights, p_tot)?;

    if add_null {
        prepared.betahat.push(0.0);
        prepared.shat2.push(f64::INFINITY);
        prepared.scale_factors = prepared.scale_factors.push(1.0);
    }

    let log_pi = ser::log_prior_weights(&pi.data);
    let stats = SerStats {
        moments_betahat: prepared.betahat.clone(),
        betahat: prepared.betahat,
        shat2: prepared.shat2,
    };
    let out = match ser::ser_from_statistics::<P>(
        &stats,
        &log_pi,
        prepared.v_init,
        opts.estimate_prior_method.into(),
        check_null_threshold,
    ) {
        Ok(out) => {
            for w in &out.warnings {
                ctx.log.push(Message {
                    class: Class::Warning,
                    text: (*w).into(),
                });
            }
            out
        }
        Err(missing) => {
            for w in missing.warnings {
                ctx.log.push(Message {
                    class: Class::Warning,
                    text: w.into(),
                });
            }
            return Err(na_condition());
        }
    };

    let e_loglik = ser::gaussian_ser_posterior_e_loglik::<P>(
        &out.alpha,
        &out.mu,
        &out.mu2,
        &stats.betahat,
        &stats.shat2,
    );
    let kl = vec![-out.lbf_model + e_loglik];
    let elbo = vec![out.lbf_model];
    let lbf = vec![out.lbf_model];
    let v = vec![out.v];

    let alpha = Mat::from_vec(1, p_tot, out.alpha).expect("1 by p_tot");
    let mu = Mat::from_vec(1, p_tot, out.mu).expect("1 by p_tot");
    let mu2 = Mat::from_vec(1, p_tot, out.mu2).expect("1 by p_tot");
    let lbf_variable = Mat::from_vec(1, p_tot, out.lbf_variable).expect("1 by p_tot");

    let null_col = add_null.then_some(p);
    let null_index = RNum::Int(if add_null {
        i32::try_from(p_tot).map_err(|_| Error::Invalid("p exceeds R's integer range".into()))?
    } else {
        0
    });

    let pip_data = susie_get_pip::<P>(
        alpha.as_ref(),
        Some(&v),
        null_col,
        None,
        false,
        prior_tol,
        None,
    )
    .map_err(finalize::post_error)?;

    // name_ser_output(model, variable_names)
    let has_names = prepared
        .variable_names
        .as_ref()
        .is_some_and(|names| names.len() == p && names.iter().any(|s| !s.is_empty()));
    let (variable_names, scale_factors, pip, z) = if has_names {
        let pip_names = prepared.variable_names.expect("checked");
        let mut all_names = pip_names.clone();
        if add_null {
            all_names.push("null".to_owned());
        }
        pi.names = Some(all_names.clone());
        let scale_factors = Vector {
            data: prepared.scale_factors.data,
            names: Some(all_names.clone()),
        };
        let pip = Vector {
            data: Cow::Owned(pip_data),
            names: Some(pip_names.clone()),
        };
        let z = Vector {
            data: prepared.z.data,
            names: Some(pip_names),
        };
        (Some(all_names), scale_factors, pip, z)
    } else {
        (
            None,
            prepared.scale_factors,
            Vector::new(pip_data),
            prepared.z,
        )
    };

    let mut fit = SusieFit {
        alpha,
        mu,
        mu2,
        v,
        kl,
        lbf,
        lbf_variable,
        sigma2: prepared.sigma2,
        pi,
        null_index,
        fitted_field: FittedField::None,
        converged: true,
        lbf_grid: None,
        slot: None,
        convergence_reason: None,
        elbo,
        niter: Some(1),
        x_column_scale_factors: Some(scale_factors),
        intercept: NA_REAL,
        fitted: None,
        sets: None,
        pip,
        z: Some(z),
        z_is_column: false,
        variable_names,
        trace: None,
        mismatch: None,
        nig: None,
        unmappable: UnmappableFit::None,
        mixture: None,
        panels: None,
        ser: Some(SerFit {
            null_weight: nw.null_weight,
            pve_adjustment: prepared.pve_adjustment,
        }),
    };

    if let Some(cov) = coverage {
        let mut cs_msgs = Messages::new();
        let sets = cs_attainable::<P>(
            &fit.view(),
            cov,
            opts.ethres,
            &CsOptions::default(),
            ctx.rng,
            &mut cs_msgs,
        )
        .map_err(finalize::post_error)?;
        // susie_ser wraps susie_get_cs_attainable in suppressMessages(), which suppresses
        // R message-class conditions (including warning_message()) while keeping R warnings.
        for msg in cs_msgs {
            if msg.class == Class::Warning {
                ctx.log.push(msg);
            }
        }
        ctx.log.push(Message::hint(SER_NO_LD_HINT));
        fit.sets = Some(sets);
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
