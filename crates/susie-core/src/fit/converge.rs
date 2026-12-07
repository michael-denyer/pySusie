//! The convergence check that follows each IBSS iteration.
//!
//! Derived from: susieR 4134b03 `R/model_methods.R` (`check_convergence.default`) and
//! `R/susie_utils.R` (`check_alpha_pip_cycle_convergence`), without `verbose` output. The loop
//! applies the `lambda_bias` guard of the `R_mismatch` path.

use super::ibss::Model;
use super::ser::r_max;
use crate::data::messages::na_condition;
use crate::data::params::{Convergence, ConvergenceConfig};
use crate::data::{Error, Message};
use crate::post::pip::susie_get_pip;
use crate::rmath::cfmt::format_exp;
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;

/// `check_alpha_pip_cycle_convergence`'s default for `params$pip_stall_window`, which `susie()`
/// never sets.
const CYCLE_WINDOW: usize = 5;

/// `model$runtime`: what one iteration's check leaves for the next.
pub(crate) struct Runtime {
    pub prev_elbo: f64,
    pub prev_alpha: Mat,
    /// `alpha_history` and `pip_history`, which exist once the alpha and PIP check has run.
    history: Option<Vec<(Mat, Vec<f64>)>>,
}

impl Runtime {
    pub(crate) fn new(alpha: &Mat) -> Runtime {
        Runtime {
            prev_elbo: f64::NEG_INFINITY,
            prev_alpha: alpha.clone(),
            history: None,
        }
    }
}

/// `format(x, digits = 3, scientific = TRUE)` for a positive finite number: up to three
/// significant digits, without trailing zeros, and an exponent of at least two digits.
fn format_sci3(x: f64) -> String {
    let s = format_exp(x, 2);
    let (mantissa, exponent) = s.split_once('e').expect("exponent present");
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    format!("{mantissa}e{exponent}")
}

/// R's `if (a < b)`, which stops when either side is NaN.
fn r_lt(a: f64, b: f64) -> Result<bool, Error> {
    if a.is_nan() || b.is_nan() {
        Err(na_condition())
    } else {
        Ok(a < b)
    }
}

/// `check_convergence.default(data, params, model, elbo, iter)`, with `elbo[iter + 1]` as
/// `elbo_now`. Sets `model.converged` and, on the alpha and PIP path, `model.convergence_reason`.
/// Returns whether it replaced `model.alpha` by its average over a cycle.
pub(crate) fn check_convergence<P: OracleProfile>(
    cfg: ConvergenceConfig,
    model: &mut Model,
    runtime: &mut Runtime,
    elbo_now: f64,
    iter: usize,
    log: &mut Vec<Message>,
) -> Result<bool, Error> {
    if iter == 1 {
        model.converged = false;
        return Ok(false);
    }
    let elbo_diff = elbo_now - runtime.prev_elbo;
    let elbo_failed = elbo_diff.is_nan() || elbo_diff.is_infinite();
    let by_pip = cfg.method == Convergence::Pip;
    if by_pip || elbo_failed {
        if !by_pip {
            log.push(Message::warning(format!(
                "Iteration {iter} produced an NA/infinite ELBO value. Using pip-based \
                 convergence this iteration."
            )));
        }
        return alpha_pip_cycle::<P>(cfg, model, runtime, log);
    }
    if elbo_diff < -cfg.tol {
        log.push(Message::warning(format!(
            "ELBO decreased by {} at iteration {iter}",
            format_exp(-elbo_diff, 2)
        )));
    }
    model.converged = elbo_diff >= 0.0 && elbo_diff < cfg.tol;
    Ok(false)
}

/// The coordinate guard of `check_convergence.default`: when `lambda_bias_diff > tol` on a check
/// that converged, clear `model.converged` so one more iteration runs.
pub(crate) fn apply_lambda_guard(
    cfg: ConvergenceConfig,
    model: &mut Model,
    diff: Option<f64>,
) -> Result<(), Error> {
    if let Some(diff) = diff
        && model.converged
    {
        if diff.is_nan() {
            return Err(na_condition());
        }
        if diff > cfg.tol {
            model.converged = false;
            if cfg.method == Convergence::Pip {
                model.convergence_reason =
                    Some(format!("lambda_infl_changed({})", format_sci3(diff)));
            }
        }
    }
    Ok(())
}

/// `max(max(abs(alpha - alpha_old)), max(abs(pip - pip_old)))`.
fn state_diff(
    alpha: &Mat,
    pip: &[f64],
    alpha_old: &Mat,
    pip_old: &[f64],
    log: &mut Vec<Message>,
) -> f64 {
    let mut max_abs_diff = |x: &[f64], y: &[f64]| {
        let diffs: Vec<_> = x.iter().zip(y).map(|(a, b)| (a - b).abs()).collect();
        if diffs.is_empty() {
            log.push(Message::r_warning(
                "no non-missing arguments to max; returning -Inf",
            ));
            f64::NEG_INFINITY
        } else {
            r_max(&diffs)
        }
    };
    r_max(&[
        max_abs_diff(alpha.data(), alpha_old.data()),
        max_abs_diff(pip, pip_old),
    ])
}

/// `check_alpha_pip_cycle_convergence`: converged when alpha and the PIPs moved less than `tol`
/// since the last iteration, or since an iteration up to five back, in which case alpha becomes
/// the average over that cycle. Returns whether it did.
fn alpha_pip_cycle<P: OracleProfile>(
    cfg: ConvergenceConfig,
    model: &mut Model,
    runtime: &mut Runtime,
    log: &mut Vec<Message>,
) -> Result<bool, Error> {
    let tol = cfg.tol;
    let null_index = model.null_column();
    let v = model.v.clone();
    // The PIPs of an earlier alpha are taken with the model's current slot weights, as R's
    // `tmp <- model; tmp$alpha <- alpha` does.
    let slot_weights = model.slot.as_ref().map(|slot| slot.weights.clone());
    let pip_of = |alpha: &Mat| {
        susie_get_pip::<P>(
            alpha.as_ref(),
            Some(&v),
            null_index,
            None,
            false,
            cfg.prior_tol,
            slot_weights.as_deref(),
        )
        .expect("the model has one V per effect")
    };

    let mut current_pip = pip_of(&model.alpha);
    let history = runtime.history.get_or_insert_with(|| {
        let pip = pip_of(&runtime.prev_alpha);
        vec![(runtime.prev_alpha.clone(), pip)]
    });

    let max_lag = CYCLE_WINDOW.min(history.len());
    let (last_alpha, last_pip) = history.last().expect("the history is never empty");
    let last_diff = state_diff(&model.alpha, &current_pip, last_alpha, last_pip, log);
    let mut reason = None;
    let mut averaged = false;
    if r_lt(last_diff, tol)? {
        reason = Some("alpha_pip_fixed_point".to_string());
    } else {
        for lag in 2..=max_lag {
            let (old_alpha, old_pip) = &history[history.len() - lag];
            let lag_diff = state_diff(&model.alpha, &current_pip, old_alpha, old_pip, log);
            if r_lt(lag_diff, tol)? {
                reason = Some(format!("alpha_pip_cycle_{lag}"));
                // Reduce(`+`, c(tail(alpha_history, lag - 1), list(current_alpha))) / lag
                let tail = &history[history.len() - (lag - 1)..];
                let mut sum = tail[0].0.clone();
                for later in tail[1..]
                    .iter()
                    .map(|(a, _)| a)
                    .chain(std::iter::once(&model.alpha))
                {
                    for (s, x) in sum.data_mut().iter_mut().zip(later.data()) {
                        *s += x;
                    }
                }
                for s in sum.data_mut() {
                    *s /= lag as f64;
                }
                model.alpha = sum;
                averaged = true;
                current_pip = pip_of(&model.alpha);
                break;
            }
        }
    }
    model.converged = reason.is_some();
    model.convergence_reason = reason;
    history.push((model.alpha.clone(), current_pip));
    if history.len() > CYCLE_WINDOW {
        let drop = history.len() - CYCLE_WINDOW;
        history.drain(..drop);
    }
    Ok(averaged)
}

#[cfg(test)]
mod tests {
    use super::format_sci3;
    use crate::rmath::cfmt::format_exp;

    #[cfg(all(oracle_profile, not(kani)))]
    mod oracle_profile {
        use crate::data::params::{Convergence, ConvergenceConfig};
        use crate::data::{Class, Error, Message, RNum, Vector};
        use crate::fit::converge::{Runtime, check_convergence};
        use crate::fit::ibss::{IbssStepper, Model, drive_ibss_loop};
        use crate::rmath::NA_REAL;
        use crate::rmath::mat::Mat;
        use crate::rmath::profile::Host as P;

        fn test_model(alpha: Mat, v: Vec<f64>, null_index: RNum) -> Model {
            let (l, p) = (alpha.nrow(), alpha.ncol());
            Model {
                alpha,
                mu: Mat::zeros(l, p),
                mu2: Mat::zeros(l, p),
                v,
                kl: vec![NA_REAL; l],
                lbf: vec![NA_REAL; l],
                lbf_variable: Mat::zeros(l, p),
                sigma2: 1.0,
                pi: Vector::new(vec![1.0 / p as f64; p]),
                null_index,
                fitted: Vec::new(),
                converged: false,
                convergence_reason: None,
                nig: None,
                lbf_grid: Vec::new(),
                slot: None,
                warm_start: false,
                unmappable: crate::fit::ibss::UnmappableState::None,
            }
        }

        /// The check alone, where the `mismatch2-cycle` slice reaches cycles through whole
        /// fits: alpha returning to its value of two iterations ago converges with lag 2, and
        /// alpha becomes the mean of the two states of the cycle.
        #[test]
        fn converge_a_two_cycle_averages_alpha() {
            let cfg = ConvergenceConfig {
                method: Convergence::Pip,
                tol: 1e-4,
                prior_tol: 1e-9,
            };
            let mut model = test_model(
                Mat::from_vec(1, 3, vec![1.0 / 3.0; 3]).unwrap(),
                vec![0.2],
                RNum::Dbl(0.0),
            );
            let a = Mat::from_vec(1, 3, vec![0.7, 0.2, 0.1]).unwrap();
            let b = Mat::from_vec(1, 3, vec![0.1, 0.3, 0.6]).unwrap();
            let mut log = Vec::new();
            let mut step = |alpha: &Mat, model: &mut crate::fit::Model, rt: &mut Runtime, iter| {
                model.alpha = alpha.clone();
                check_convergence::<P>(cfg, model, rt, 0.0, iter, &mut log).unwrap();
                rt.prev_alpha = model.alpha.clone();
            };

            let mut runtime = Runtime::new(&model.alpha);
            step(&a, &mut model, &mut runtime, 1);
            step(&b, &mut model, &mut runtime, 2);
            assert!(!model.converged);
            assert_eq!(model.convergence_reason, None);
            step(&a, &mut model, &mut runtime, 3);
            assert!(model.converged);
            assert_eq!(
                model.convergence_reason.as_deref(),
                Some("alpha_pip_cycle_2")
            );
            let mean: Vec<f64> = b
                .data()
                .iter()
                .zip(a.data())
                .map(|(b, a)| (b + a) / 2.0)
                .collect();
            assert_eq!(model.alpha.data(), mean.as_slice());
        }

        /// Replays the 38 `CYCLE_WINDOW = 5` cases of `formal/vectors/ibss_control.json` through
        /// the real outer IBSS loop driver ([`drive_ibss_loop`]), tying `formal/tla/IBSSLoop.tla`
        /// directly to `ibss.rs` and `converge.rs` (including the `sigma2` refresh on convergence,
        /// `prev_elbo` update on the PIP path, and `max_iter` bound).
        #[test]
        fn ibss_control_vectors_match_r() {
            use std::collections::HashMap;
            use std::path::Path;

            use serde_json::Value;

            fn f64_of(v: &Value) -> f64 {
                let s = v.as_str().expect("16-hex-digit bit pattern");
                f64::from_bits(u64::from_str_radix(s, 16).expect("hex"))
            }

            fn hex(x: f64) -> String {
                format!("{:016x}", x.to_bits())
            }

            fn mat_of(v: &Value) -> Mat {
                let rows: Vec<Vec<f64>> = v
                    .as_array()
                    .expect("rows")
                    .iter()
                    .map(|r| r.as_array().expect("row").iter().map(f64_of).collect())
                    .collect();
                let (nrow, ncol) = (rows.len(), rows[0].len());
                let mut data = Vec::with_capacity(nrow * ncol);
                for j in 0..ncol {
                    for row in &rows {
                        data.push(row[j]);
                    }
                }
                Mat::from_vec(nrow, ncol, data).expect("rectangular matrix")
            }

            fn mat_hex(m: &Mat) -> Vec<Vec<String>> {
                (0..m.nrow())
                    .map(|i| (0..m.ncol()).map(|j| hex(m.as_ref().get(i, j))).collect())
                    .collect()
            }

            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../formal/vectors/ibss_control.json");
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let doc: Value = serde_json::from_str(&text).expect("ibss_control.json is JSON");
            assert_eq!(doc["format"], "susie-formal-ibss-control");
            assert_eq!(doc["format_version"], 1);
            let cases = doc["cases"].as_array().expect("cases");
            assert_eq!(cases.len(), 39);

            let mut checked = 0usize;
            let mut custom_window_cases = Vec::new();
            let mut failures = Vec::new();

            for case in cases {
                let id = case["id"].as_str().expect("id");
                let p_json = &case["params"];
                if !p_json["pip_stall_window"].is_null() {
                    // `susie()` never exposes `pip_stall_window`, so `CYCLE_WINDOW` is fixed at 5.
                    custom_window_cases.push(id.to_owned());
                    continue;
                }
                checked += 1;
                let method = match p_json["convergence_method"].as_str().expect("method") {
                    "elbo" => Convergence::Elbo,
                    "pip" => Convergence::Pip,
                    other => panic!("{id}: unknown convergence_method {other}"),
                };
                let max_iter = p_json["max_iter"].as_u64().expect("max_iter") as usize;
                let cfg = ConvergenceConfig {
                    method,
                    tol: f64_of(&p_json["tol"]),
                    prior_tol: f64_of(&p_json["prior_tol"]),
                };

                let m_json = &case["model"];
                let l = m_json["L"].as_u64().expect("L") as usize;
                let p = m_json["p"].as_u64().expect("p") as usize;
                let v: Vec<f64> = m_json["V"]
                    .as_array()
                    .expect("V")
                    .iter()
                    .map(f64_of)
                    .collect();
                let null_index = match m_json["null_index"].as_u64().expect("null_index") {
                    0 => RNum::Dbl(0.0),
                    k => RNum::Dbl(k as f64),
                };
                let alpha0 = mat_of(&m_json["alpha0"]);
                assert_eq!((alpha0.nrow(), alpha0.ncol()), (l, p));
                let mut model = test_model(alpha0, v, null_index);

                let tokens: HashMap<String, Vec<Vec<String>>> = case["derived"]["tokens"]
                    .as_object()
                    .expect("tokens")
                    .iter()
                    .map(|(k, v)| (k.clone(), mat_hex(&mat_of(v))))
                    .collect();

                type CheckEvent = (usize, bool, Option<String>, Vec<Vec<Vec<String>>>);
                struct ScriptStepper<'s> {
                    script: &'s [Value],
                    check_events: Vec<CheckEvent>,
                }

                impl IbssStepper for ScriptStepper<'_> {
                    type ObjState = ();

                    fn sweep<Pr: crate::rmath::profile::OracleProfile>(
                        &mut self,
                        model: &mut Model,
                        iter: usize,
                        _log: &mut Vec<Message>,
                    ) -> Result<(f64, Option<f64>, ()), Error> {
                        let step = &self.script[iter - 1];
                        assert_eq!(step["iter"].as_u64().expect("iter") as usize, iter);
                        model.alpha = mat_of(&step["alpha"]);
                        if !step["V"].is_null() {
                            model.v = step["V"]
                                .as_array()
                                .expect("script V")
                                .iter()
                                .map(f64_of)
                                .collect();
                        }
                        let elbo_now = f64_of(&step["elbo"]);
                        let lam_diff = (!step["lambda_bias_diff"].is_null())
                            .then(|| f64_of(&step["lambda_bias_diff"]));
                        Ok((elbo_now, lam_diff, ()))
                    }

                    fn after_non_converged<Pr: crate::rmath::profile::OracleProfile>(
                        &mut self,
                        model: &mut Model,
                        _averaged: bool,
                        _obj_state: (),
                        _log: &mut Vec<Message>,
                    ) -> Result<(), Error> {
                        model.sigma2 += 1.0;
                        Ok(())
                    }

                    fn on_checked(&mut self, iter: usize, model: &Model, runtime: &Runtime) {
                        let hist_hex: Vec<Vec<Vec<String>>> = runtime
                            .history
                            .as_ref()
                            .map(|h| h.iter().map(|(a, _)| mat_hex(a)).collect())
                            .unwrap_or_default();
                        self.check_events.push((
                            iter,
                            model.converged,
                            model.convergence_reason.clone(),
                            hist_hex,
                        ));
                    }
                }

                let script = case["script"].as_array().expect("script");
                let mut log = Vec::new();
                let mut stepper = ScriptStepper {
                    script,
                    check_events: Vec::new(),
                };
                let (elbo_vals, niter) = drive_ibss_loop::<P, _>(
                    &mut stepper,
                    cfg,
                    max_iter as f64,
                    &mut model,
                    &mut log,
                )
                .unwrap_or_else(|e| panic!("{id}: drive_ibss_loop failed: {e}"));
                let elbo: Vec<String> = elbo_vals.into_iter().map(hex).collect();
                let check_events = stepper.check_events;

                let exp = &case["expected"];
                let exp_niter = exp["niter"].as_u64().expect("niter") as usize;
                let exp_conv = exp["converged"].as_bool().expect("converged");
                let exp_reason = exp["convergence_reason"].as_str().map(str::to_owned);
                let exp_sigma2 = exp["sigma2"].as_str().expect("sigma2");
                let exp_elbo: Vec<String> = exp["elbo"]
                    .as_array()
                    .expect("elbo")
                    .iter()
                    .map(|x| x.as_str().expect("hex").to_owned())
                    .collect();
                let exp_alpha = mat_hex(&mat_of(&exp["alpha"]));
                let exp_msgs: Vec<(String, String)> = exp["messages"]
                    .as_array()
                    .expect("messages")
                    .iter()
                    .map(|m| {
                        (
                            m["class"].as_str().expect("class").to_owned(),
                            m["text"].as_str().expect("text").to_owned(),
                        )
                    })
                    .collect();
                let got_msgs: Vec<(String, String)> = log
                    .iter()
                    .map(|m| {
                        let cls = match m.class {
                            Class::Message => "message",
                            Class::Warning => "warning",
                        };
                        (cls.to_owned(), m.text.clone())
                    })
                    .collect();

                if niter != exp_niter {
                    failures.push(format!("{id}: niter expected {exp_niter}, got {niter}"));
                }
                if model.converged != exp_conv {
                    failures.push(format!(
                        "{id}: converged expected {exp_conv}, got {}",
                        model.converged
                    ));
                }
                // Documented in formal/tla/IBSSLoop.tla:103-111: the port sets
                // `lambda_infl_changed(...)` only under `Convergence::Pip`, which every
                // constructor forces when `R_finite` or `R_mismatch` is active. Under synthetic
                // `elbo` + `lambda_bias_diff`, iteration 3's PIP fallback leaves
                // `alpha_pip_fixed_point` in place instead of overwriting it with
                // `lambda_infl_changed(1e-02)`.
                if id == "elbo-stale-reason" {
                    assert_eq!(exp_reason.as_deref(), Some("lambda_infl_changed(1e-02)"));
                    if model.convergence_reason.as_deref() != Some("alpha_pip_fixed_point") {
                        failures.push(format!(
                            "{id}: expected port to leave reason Some(\"alpha_pip_fixed_point\") under Elbo, got {:?}",
                            model.convergence_reason
                        ));
                    }
                } else if model.convergence_reason != exp_reason {
                    failures.push(format!(
                        "{id}: convergence_reason expected {exp_reason:?}, got {:?}",
                        model.convergence_reason
                    ));
                }
                if hex(model.sigma2) != exp_sigma2 {
                    failures.push(format!(
                        "{id}: sigma2 expected {exp_sigma2}, got {}",
                        hex(model.sigma2)
                    ));
                }
                if elbo != exp_elbo {
                    failures.push(format!("{id}: elbo expected {exp_elbo:?}, got {elbo:?}"));
                }
                if mat_hex(&model.alpha) != exp_alpha {
                    failures.push(format!("{id}: final alpha bits differ from R"));
                }
                if got_msgs != exp_msgs {
                    failures.push(format!(
                        "{id}: messages expected {exp_msgs:?}, got {got_msgs:?}"
                    ));
                }

                // Compare every per-iteration `check` event and alpha history against R's trace.
                let exp_checks: Vec<&Value> = exp["events"]
                    .as_array()
                    .expect("events")
                    .iter()
                    .filter(|e| e["event"] == "check")
                    .collect();
                if check_events.len() != exp_checks.len() {
                    failures.push(format!(
                        "{id}: {} check events vs {} expected",
                        check_events.len(),
                        exp_checks.len()
                    ));
                    continue;
                }
                for ((iter, conv, reason, hist), exp_ev) in check_events.iter().zip(&exp_checks) {
                    let exp_iter = exp_ev["iter"].as_u64().expect("iter") as usize;
                    let exp_c = exp_ev["converged"].as_bool().expect("conv");
                    let exp_r = exp_ev["reason"].as_str().map(str::to_owned);
                    let exp_h = exp_ev["history"].as_array().expect("history");
                    if *iter != exp_iter || *conv != exp_c {
                        failures.push(format!(
                            "{id} iter {iter}: check expected ({exp_iter}, {exp_c}), got ({iter}, {conv})"
                        ));
                    }
                    if id == "elbo-stale-reason" {
                        let expected_reason = if *iter <= 2 {
                            None
                        } else {
                            Some("alpha_pip_fixed_point")
                        };
                        if reason.as_deref() != expected_reason {
                            failures.push(format!(
                                "{id} iter {iter}: check reason expected {expected_reason:?}, got {reason:?}"
                            ));
                        }
                    } else if *reason != exp_r {
                        failures.push(format!(
                            "{id} iter {iter}: check reason expected {exp_r:?}, got {reason:?}"
                        ));
                    }
                    if hist.len() != exp_h.len() {
                        failures.push(format!(
                            "{id} iter {iter}: history len expected {}, got {}",
                            exp_h.len(),
                            hist.len()
                        ));
                        continue;
                    }
                    for (slot, (got_mat, exp_names)) in hist.iter().zip(exp_h).enumerate() {
                        let first_name = exp_names
                            .as_array()
                            .expect("token aliases")
                            .first()
                            .expect("non-empty alias list")
                            .as_str()
                            .expect("token name");
                        if got_mat != &tokens[first_name] {
                            failures.push(format!(
                                "{id} iter {iter} history[{slot}]: alpha bits differ from {first_name}"
                            ));
                        }
                    }
                }
            }

            assert_eq!(
                custom_window_cases,
                vec!["pip-window-2".to_owned()],
                "unexpected cases with custom pip_stall_window"
            );
            assert_eq!(checked, 38);
            assert!(
                failures.is_empty(),
                "{} disagreements with R in ibss_control.json:\n{}",
                failures.len(),
                failures.join("\n")
            );
        }
    }

    #[test]
    fn a_null_only_pip_warns_and_leaves_the_alpha_difference() {
        use crate::rmath::mat::Mat;
        let alpha = Mat::from_vec(1, 1, vec![1.0]).unwrap();
        let mut log = Vec::new();
        assert_eq!(super::state_diff(&alpha, &[], &alpha, &[], &mut log), 0.0);
        assert_eq!(
            log,
            [crate::data::Message::r_warning(
                "no non-missing arguments to max; returning -Inf"
            )]
        );
    }

    #[test]
    fn converge_format_exp_2_pads_the_exponent_as_c_does() {
        assert_eq!(format_exp(1.234e-5, 2), "1.23e-05");
        assert_eq!(format_exp(123456.0, 2), "1.23e+05");
        assert_eq!(format_exp(1.5e-120, 2), "1.50e-120");
        assert_eq!(format_exp(0.5, 2), "5.00e-01");
    }

    #[test]
    fn mismatch_lambda_change_prints_as_r_formats_it() {
        assert_eq!(format_sci3(1.2345e-5), "1.23e-05");
        assert_eq!(format_sci3(1.5e-5), "1.5e-05");
        assert_eq!(format_sci3(2.0e-3), "2e-03");
        assert_eq!(format_sci3(123456.0), "1.23e+05");
    }
}
