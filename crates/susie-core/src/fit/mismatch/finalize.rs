//! Finalization and `track_fit` summaries for `R_finite` and `R_mismatch` fits.
//!
//! Derived from: susieR 4134b03 `R/iterative_bayesian_stepwise_selection.R` (`ibss_finalize`),
//! `R/susie_track.R` (`make_track_diagnosis`, `make_track_cs_sensitivity`) and `R/susie.R`
//! (`susie_rss`).

use super::super::finalize::{self, SusieFit};
use super::super::ibss::{FitContext, Fitted, Model};
use super::super::ss_methods::Ss;
use super::super::track::{CsSensitivity, DiagnosisFinal, DiagnosisIteration, TrackDiagnosis};
use super::super::workhorse::FitData;
use super::kernels::summarize_bf_attenuation;
use super::rss_params;
use super::types::{MismatchFit, MismatchInit};
use crate::data::RssData;
use crate::data::messages::{Error, Message};
use crate::data::params::{Params, RMismatch};
use crate::data::robj::{RNum, Vector};
use crate::post::CredibleSets;
use crate::rmath::NA_REAL;
use crate::rmath::profile::OracleProfile;

/// The message `ibss_finalize` raises, twice, when the reliability flag is set.
fn unreliable_message(has_ser_model: bool) -> String {
    let mut msg = String::from(
        "Possible summary statistics and R reference mismatch detected. Fine-mapping results \
         may be unreliable; inspect fit$R_finite_diagnostics for details.",
    );
    if has_ser_model {
        msg.push_str(
            " A one-effect diagnostic is available at fit$R_finite_diagnostics$ser_model; it is \
             a one-effect credible-set model as in Maller et al. 2012, and its alpha row is the \
             PIP.",
        );
    }
    msg
}

impl FitData for RssData<'_> {
    type Methods<'m>
        = Ss<'m>
    where
        Self: 'm;

    fn methods<P: OracleProfile>(&self) -> Ss<'_> {
        if self.r_finite_b.is_some() {
            Ss::with_rss(self)
        } else {
            Ss::new(&self.ss)
        }
    }

    fn var_y<P: OracleProfile>(&self) -> f64 {
        self.ss.var_y::<P>()
    }

    fn p(&self) -> RNum {
        self.ss.p
    }

    /// `ibss_finalize` for `susie_rss`: delegates to plain `ss` when `R_finite_B` is unset, and
    /// attaches `R_finite_diagnostics` / `R_mismatch` fields otherwise.
    fn finalize<P: OracleProfile>(
        &self,
        params: &Params,
        model: Model,
        mut fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        if self.r_finite_b.is_none() {
            return finalize::ibss_finalize_ss::<P>(&self.ss, params, model, fitted, ctx);
        }
        let data = self;
        let rss = rss_params(params);
        let state = fitted
            .mismatch
            .take()
            .expect("the mismatch correction leaves its state");
        let (base, base_names) = data
            .r_finite_diagnostics
            .clone()
            .expect("set with R_finite_B");

        // A warm start restores the one-effect diagnostics its model_init carries, over any
        // this fit made itself.
        let carried = params
            .model_init
            .as_ref()
            .filter(|_| data.r_mismatch != RMismatch::None);
        let init_carried =
            state.init.is_none() && carried.is_some_and(|c| c.mismatch_init.is_some());
        let ser_model = carried.and_then(|c| c.ser_model.clone()).or(state.ser);
        let init = carried
            .and_then(|c| c.mismatch_init.clone())
            .or(state.init)
            .map(|record| MismatchInit {
                record,
                carried: init_carried,
            });

        let mut fit = finalize::ibss_finalize_ss::<P>(&data.ss, params, model, fitted, ctx)?;

        let bf = state.attenuation.as_ref().map(|d| {
            let sets: Vec<(usize, Vec<usize>)> = fit
                .credible_sets()
                .iter()
                .map(|s| (s.effect, s.variables.clone()))
                .collect();
            summarize_bf_attenuation::<P>(d, &fit.alpha, &sets, rss.r_sensitivity_threshold)
        });
        let artifact = state.region.as_ref().is_some_and(|r| r.artifact_flag);
        let reliability = artifact || bf.as_ref().is_some_and(|b| b.flag);
        if reliability {
            let msg = unreliable_message(ser_model.is_some());
            ctx.log.push(Message::warning(&msg));
            ctx.log.push(Message::r_warning(msg));
        }
        let b = if data.r_finite_b_is_integer {
            RNum::Int(base.b as i32)
        } else {
            RNum::Dbl(base.b)
        };
        let mismatch = MismatchFit {
            mode: data.r_mismatch,
            b,
            lambda: state.lambda,
            region: state.region,
            init,
            trace: (!state.trace.is_empty()).then_some(state.trace),
            base,
            base_names,
            per_variable_penalty: state
                .inflation
                .map(|infl| infl.iter().map(|v| v - 1.0).collect()),
            ser_model,
            bf_attenuation: bf,
            set_names: fit
                .credible_sets()
                .iter()
                .map(|s| format!("L{}", s.effect + 1))
                .collect(),
            r_reliability_flag: reliability,
            ser_fallback: false,
        };
        if let Some(track) = &mut fit.trace {
            track.diagnosis = Some(track_diagnosis(&mismatch));
            track.cs_sensitivity = track_cs_sensitivity(&mismatch, fit.sets.as_ref(), &fit.pip);
        }
        fit.mismatch = Some(mismatch);
        Ok(fit)
    }
}

/// `make_track_diagnosis(fit)`: the sweeps of the `R_mismatch` trace, and the fit's last values.
fn track_diagnosis(m: &MismatchFit) -> TrackDiagnosis {
    let sweeps: Vec<DiagnosisIteration> = m
        .trace
        .iter()
        .flatten()
        .filter(|row| !row.init_ser)
        .enumerate()
        .map(|(i, row)| DiagnosisIteration {
            iteration: i as i32 + 1,
            lambda_bias: row.lambda_bias,
            b_effective: row.b_corrected,
            b: m.b.value(),
            sigma2: row.sigma2,
            mean_r2: row.mean_r2,
            median_r2: row.median_r2,
            max_r2: row.max_r2,
            mean_s: row.mean_s,
            median_s: row.median_s,
            max_s: row.max_s,
            cor_r2_s: row.cor_r2_s,
            q_art: row.q_art,
            artifact_flag: row.artifact_flag,
            low_eigen_count: f64::from(row.low_eigen_count),
        })
        .collect();
    TrackDiagnosis {
        iteration: (!sweeps.is_empty()).then_some(sweeps),
        last: DiagnosisFinal {
            lambda_bias: m.lambda.map_or(NA_REAL, |l| l.lambda_bias),
            b_effective: m.lambda.map_or(NA_REAL, |l| l.b_corrected),
            b: m.b.value(),
            q_art: m.region.as_ref().map_or(NA_REAL, |r| r.q_art),
            artifact_flag: m.region.as_ref().map(|r| r.artifact_flag),
            r_sensitivity_flag: m.r_sensitivity_flag(),
            r_reliability_flag: Some(m.r_reliability_flag),
            low_eigen_count: m
                .region
                .as_ref()
                .map_or(NA_REAL, |r| r.low_eigen_count as f64),
        },
    }
}

/// `make_track_cs_sensitivity(fit)`: one row per credible set, or `None` without an attenuation
/// summary or without a set.
fn track_cs_sensitivity(
    m: &MismatchFit,
    sets: Option<&CredibleSets>,
    pip: &Vector<'_>,
) -> Option<Vec<CsSensitivity>> {
    let ba = m.bf_attenuation.as_ref()?;
    let sets = sets?;
    if sets.sets.is_empty() {
        return None;
    }
    let rows = sets
        .sets
        .iter()
        .enumerate()
        .map(|(i, set)| {
            let cs_max = ba.cs_max[i];
            let top = ba.cs_top_variable[i];
            CsSensitivity {
                cs: m.set_names[i].clone(),
                effect: set.effect as i32 + 1,
                cs_size: set.variables.len() as i32,
                cs_max_bf_attenuation: cs_max,
                cs_weighted_bf_attenuation: ba.cs_weighted[i],
                cs_sensitivity_label: ba.cs_label[i].map(str::to_string),
                is_sensitive: cs_max.is_finite()
                    && ba.threshold.is_finite()
                    && cs_max >= ba.threshold,
                threshold: ba.threshold,
                top_sensitive_variable: top,
                // names(fit$pip)[top_var], NA past the PIPs, which leave the null column out.
                top_sensitive_variable_name: top
                    .and_then(|t| pip.names.as_ref()?.get(t as usize - 1).cloned()),
                top_sensitive_variable_attenuation: ba.cs_top_attenuation[i],
            }
        })
        .collect();
    Some(rows)
}
