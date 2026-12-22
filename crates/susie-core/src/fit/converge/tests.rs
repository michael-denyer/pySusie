use super::format_sci3;
use crate::rmath::cfmt::format_exp;

#[cfg(all(oracle_profile, not(kani)))]
mod oracle_profile {
    use std::fmt::Debug;
    use std::path::Path;

    use serde_json::Value;

    use crate::data::params::{Convergence, ConvergenceConfig};
    use crate::data::{Class, Error, Message, RNum, Vector};
    use crate::fit::converge::{Runtime, check_convergence};
    use crate::fit::ibss::{IbssStepper, Model, drive_ibss_loop};
    use crate::rmath::NA_REAL;
    use crate::rmath::mat::Mat;
    use crate::rmath::profile::{Host as P, OracleProfile};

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

    /// A matrix's rows, each value as the 16 hex digits of its bit pattern.
    type Bits = Vec<Vec<String>>;

    fn hex(x: f64) -> String {
        format!("{:016x}", x.to_bits())
    }

    fn mat_hex(m: &Mat) -> Bits {
        (0..m.nrow())
            .map(|i| (0..m.ncol()).map(|j| hex(m.as_ref().get(i, j))).collect())
            .collect()
    }

    fn f64_of(v: &Value) -> f64 {
        let s = v.as_str().expect("16-hex-digit bit pattern");
        f64::from_bits(u64::from_str_radix(s, 16).expect("hex"))
    }

    fn vec_of(v: &Value) -> Vec<f64> {
        v.as_array().expect("values").iter().map(f64_of).collect()
    }

    fn mat_of(v: &Value) -> Mat {
        let rows: Vec<Vec<f64>> = v.as_array().expect("rows").iter().map(vec_of).collect();
        let (nrow, ncol) = (rows.len(), rows[0].len());
        let mut data = Vec::with_capacity(nrow * ncol);
        for j in 0..ncol {
            for row in &rows {
                data.push(row[j]);
            }
        }
        Mat::from_vec(nrow, ncol, data).expect("rectangular matrix")
    }

    fn count_of(v: &Value) -> usize {
        v.as_u64().expect("count") as usize
    }

    fn string_of(v: &Value) -> Option<String> {
        v.as_str().map(str::to_owned)
    }

    /// The model's state after one iteration's convergence check, with the alpha history.
    #[derive(Debug, PartialEq)]
    struct Check {
        iter: usize,
        converged: bool,
        reason: Option<String>,
        history: Vec<Bits>,
    }

    /// What a run of the loop leaves, in R or in the port.
    struct Outcome {
        niter: usize,
        converged: bool,
        reason: Option<String>,
        sigma2: String,
        elbo: Vec<String>,
        alpha: Bits,
        messages: Vec<(String, String)>,
        checks: Vec<Check>,
    }

    /// Stands in for the sweeps of a fit with the values that a case scripts for each iteration.
    struct ScriptStepper<'s> {
        script: &'s [Value],
        checks: Vec<Check>,
    }

    impl IbssStepper for ScriptStepper<'_> {
        type ObjState = ();

        fn sweep<Pr: OracleProfile>(
            &mut self,
            model: &mut Model,
            iter: usize,
            _log: &mut Vec<Message>,
        ) -> Result<(f64, Option<f64>, ()), Error> {
            let step = &self.script[iter - 1];
            assert_eq!(count_of(&step["iter"]), iter);
            model.alpha = mat_of(&step["alpha"]);
            if !step["V"].is_null() {
                model.v = vec_of(&step["V"]);
            }
            let lambda_bias_diff = &step["lambda_bias_diff"];
            let lambda_bias_diff = (!lambda_bias_diff.is_null()).then(|| f64_of(lambda_bias_diff));
            Ok((f64_of(&step["elbo"]), lambda_bias_diff, ()))
        }

        fn after_non_converged<Pr: OracleProfile>(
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
            let history = runtime.history.iter().flatten();
            self.checks.push(Check {
                iter,
                converged: model.converged,
                reason: model.convergence_reason.clone(),
                history: history.map(|(alpha, _)| mat_hex(alpha)).collect(),
            });
        }
    }

    /// Runs the real loop driver on a case's script.
    fn port_outcome(case: &Value) -> Outcome {
        let params = &case["params"];
        let cfg = ConvergenceConfig {
            method: match params["convergence_method"].as_str().expect("method") {
                "elbo" => Convergence::Elbo,
                "pip" => Convergence::Pip,
                other => panic!("unknown convergence_method {other}"),
            },
            tol: f64_of(&params["tol"]),
            prior_tol: f64_of(&params["prior_tol"]),
        };
        let start = &case["model"];
        let alpha = mat_of(&start["alpha0"]);
        assert_eq!(
            (alpha.nrow(), alpha.ncol()),
            (count_of(&start["L"]), count_of(&start["p"]))
        );
        let null_index = RNum::Dbl(count_of(&start["null_index"]) as f64);
        let mut model = test_model(alpha, vec_of(&start["V"]), null_index);
        let mut stepper = ScriptStepper {
            script: case["script"].as_array().expect("script"),
            checks: Vec::new(),
        };
        let mut log = Vec::new();
        let max_iter = count_of(&params["max_iter"]) as f64;
        let (elbo, niter) =
            drive_ibss_loop::<P, _>(&mut stepper, cfg, max_iter, &mut model, &mut log)
                .unwrap_or_else(|e| panic!("{}: drive_ibss_loop failed: {e}", case["id"]));
        let message = |m: Message| {
            let class = match m.class {
                Class::Message => "message",
                Class::Warning => "warning",
            };
            (class.to_owned(), m.text)
        };
        Outcome {
            niter,
            converged: model.converged,
            reason: model.convergence_reason,
            sigma2: hex(model.sigma2),
            elbo: elbo.into_iter().map(hex).collect(),
            alpha: mat_hex(&model.alpha),
            messages: log.into_iter().map(message).collect(),
            checks: stepper.checks,
        }
    }

    /// What the case records of R's loop.
    fn r_outcome(case: &Value) -> Outcome {
        let expected = &case["expected"];
        // The history names each alpha by its tokens, which all stand for the same matrix.
        let alpha_named = |names: &Value| {
            let name = names[0].as_str().expect("token name");
            mat_hex(&mat_of(&case["derived"]["tokens"][name]))
        };
        let check = |event: &Value| Check {
            iter: count_of(&event["iter"]),
            converged: event["converged"].as_bool().expect("converged"),
            reason: string_of(&event["reason"]),
            history: event["history"]
                .as_array()
                .expect("history")
                .iter()
                .map(alpha_named)
                .collect(),
        };
        let message = |m: &Value| {
            (
                string_of(&m["class"]).expect("class"),
                string_of(&m["text"]).expect("text"),
            )
        };
        let messages = expected["messages"].as_array().expect("messages");
        let events = expected["events"].as_array().expect("events");
        Outcome {
            niter: count_of(&expected["niter"]),
            converged: expected["converged"].as_bool().expect("converged"),
            reason: string_of(&expected["convergence_reason"]),
            sigma2: string_of(&expected["sigma2"]).expect("sigma2"),
            elbo: vec_of(&expected["elbo"]).into_iter().map(hex).collect(),
            alpha: mat_hex(&mat_of(&expected["alpha"])),
            messages: messages.iter().map(message).collect(),
            checks: events
                .iter()
                .filter(|e| e["event"] == "check")
                .map(check)
                .collect(),
        }
    }

    /// The reasons that the port leaves in the case `elbo-stale-reason`, in place of R's.
    ///
    /// Documented in formal/tla/IBSSLoop.tla:103-111: the port sets `lambda_infl_changed(...)`
    /// only under `Convergence::Pip`, which every constructor forces when `R_finite` or
    /// `R_mismatch` is active. Under synthetic `elbo` + `lambda_bias_diff`, iteration 3's PIP
    /// fallback leaves `alpha_pip_fixed_point` in place instead of overwriting it with
    /// `lambda_infl_changed(1e-02)`.
    fn expect_the_port_s_stale_reason(r: &mut Outcome) {
        assert_eq!(r.reason.as_deref(), Some("lambda_infl_changed(1e-02)"));
        let fixed_point = Some("alpha_pip_fixed_point".to_owned());
        for check in &mut r.checks {
            check.reason = fixed_point.clone().filter(|_| check.iter > 2);
        }
        r.reason = fixed_point;
    }

    /// One line for each part of the outcome in which the port differs from R.
    fn differences(r: &Outcome, port: &Outcome) -> Vec<String> {
        fn differ<T: PartialEq + Debug>(what: &str, r: &T, port: &T) -> Option<String> {
            (r != port).then(|| format!("{what}: expected {r:?}, got {port:?}"))
        }
        let checks = r.checks.iter().zip(&port.checks);
        [
            differ("niter", &r.niter, &port.niter),
            differ("converged", &r.converged, &port.converged),
            differ("convergence_reason", &r.reason, &port.reason),
            differ("sigma2", &r.sigma2, &port.sigma2),
            differ("elbo", &r.elbo, &port.elbo),
            differ("final alpha", &r.alpha, &port.alpha),
            differ("messages", &r.messages, &port.messages),
            differ("number of checks", &r.checks.len(), &port.checks.len()),
        ]
        .into_iter()
        .chain(checks.map(|(r, port)| differ("check", r, port)))
        .flatten()
        .collect()
    }

    /// Replays the 38 `CYCLE_WINDOW = 5` cases of `formal/vectors/ibss_control.json` through
    /// the real outer IBSS loop driver ([`drive_ibss_loop`]), tying `formal/tla/IBSSLoop.tla`
    /// directly to `ibss.rs` and `converge.rs` (including the `sigma2` refresh on convergence,
    /// `prev_elbo` update on the PIP path, and `max_iter` bound).
    #[test]
    fn ibss_control_vectors_match_r() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../formal/vectors/ibss_control.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let doc: Value = serde_json::from_str(&text).expect("ibss_control.json is JSON");
        assert_eq!(doc["format"], "susie-formal-ibss-control");
        assert_eq!(doc["format_version"], 1);

        // `susie()` never exposes `pip_stall_window`, so `CYCLE_WINDOW` is fixed at 5.
        let (replayed, custom_window): (Vec<&Value>, Vec<&Value>) = doc["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .partition(|case| case["params"]["pip_stall_window"].is_null());
        assert_eq!(replayed.len(), 38);
        let custom_window: Vec<&Value> = custom_window.iter().map(|case| &case["id"]).collect();
        assert_eq!(custom_window, ["pip-window-2"]);

        let mut failures = Vec::new();
        for case in replayed {
            let id = case["id"].as_str().expect("id");
            let mut r = r_outcome(case);
            if id == "elbo-stale-reason" {
                expect_the_port_s_stale_reason(&mut r);
            }
            let found = differences(&r, &port_outcome(case));
            failures.extend(found.into_iter().map(|d| format!("{id}: {d}")));
        }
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
