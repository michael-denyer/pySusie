//! The compact fitting history of `track_fit = TRUE`: one snapshot of the model before each
//! iteration and one of the finished fit.
//!
//! Derived from: susieR 4134b03 `R/susie_track.R` (`make_track_snapshot`,
//! `summarize_track_snapshot`, `make_susie_track_history`, `make_track_meta`, `track_top_lbf`,
//! `track_max_lbf`), `R/generic_methods.R` (`track_ibss_fit.default`) and R 4.5.2
//! `src/appl/maxcol.c` (`R_max_col`, `ties.method = "first"`), outside `tau2`. `fit::mismatch`
//! fills `diagnosis` and `cs_sensitivity` (`make_track_diagnosis`, `make_track_cs_sensitivity`)
//! for a fit with `R_finite_diagnostics`.

use super::ibss::{Model, row};
use super::ser::r_max;
use crate::post::pip::pip_from_alpha;
use crate::rmath::NA_REAL;
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// One row of `trace$alpha`: an alpha of at least `1 / p` in an effect whose largest alpha is at
/// least `2 / p`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackAlpha {
    /// `None` where R has `NA_integer_`: the last snapshot of `ibss_finalize` without `iter`.
    pub iteration: Option<i32>,
    /// The effect, from 1.
    pub effect: i32,
    /// The variable, from 1.
    pub variable: i32,
    /// `None` is R's `NA`, which the null column gets when the variables are named.
    pub variable_name: Option<String>,
    pub alpha: f64,
}

/// One row of `trace$effect`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackEffect {
    /// `None` where R has `NA_integer_`, as in [`TrackAlpha`].
    pub iteration: Option<i32>,
    pub effect: i32,
    pub v: f64,
    pub sigma2: f64,
    /// `model$lambda_bias`, NA outside `R_mismatch`.
    pub lambda_bias: f64,
    pub effect_lbf: f64,
    /// The first variable with the largest alpha, from 1.
    pub top_variable: i32,
    pub top_variable_name: Option<String>,
    pub top_alpha: f64,
    pub top_lbf: f64,
    pub max_lbf_variable: f64,
    pub kept_effect: bool,
    pub n_alpha_above_background: f64,
    pub alpha_mass_above_background: f64,
    /// The effect's slot weight, a column only a fit with a slot prior has.
    pub slot_weight: Option<f64>,
    /// `track_vector(model$tau2, L)`, a column only a SuSiE-inf or SuSiE-ash fit has: `tau2` on
    /// the first effect's row and NA on the others.
    pub tau2: Option<f64>,
}

/// One row of `trace$iteration`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackIteration {
    /// `None` where R has `NA_integer_`, as in [`TrackAlpha`].
    pub iteration: Option<i32>,
    pub sigma2: f64,
    /// `model$lambda_bias`, NA outside `R_mismatch`.
    pub lambda_bias: f64,
    pub max_alpha: f64,
    pub n_effects_kept: i32,
    pub n_effects_alpha_gt_half: i32,
    pub max_pip: f64,
    pub n_pip_gt_0_1: i32,
    pub n_alpha_entries: i32,
}

/// `trace$meta`. Its `alpha_is_thresholded` is always `TRUE`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackMeta {
    /// `length(fit$pip)`, which leaves the null column out.
    pub p: i32,
    pub l: i32,
    /// `fit$niter`: `None` where R has `NA_integer_`.
    pub niter: Option<i32>,
    pub min_max_alpha: f64,
    pub min_alpha: f64,
    pub variable_names: Option<Vec<String>>,
}

/// One row of `trace$diagnosis$iteration`: a sweep's row of the `R_mismatch` trace.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosisIteration {
    /// The sweep, from 1, not counting the one-effect start.
    pub iteration: i32,
    pub lambda_bias: f64,
    pub b_effective: f64,
    pub b: f64,
    pub sigma2: f64,
    pub mean_r2: f64,
    pub median_r2: f64,
    pub max_r2: f64,
    pub mean_s: f64,
    pub median_s: f64,
    pub max_s: f64,
    pub cor_r2_s: f64,
    pub q_art: f64,
    pub artifact_flag: bool,
    pub low_eigen_count: f64,
}

/// The one row of `trace$diagnosis$final`. A number the fit does not have is NA, and a flag it
/// does not have is `None`.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosisFinal {
    pub lambda_bias: f64,
    pub b_effective: f64,
    pub b: f64,
    pub q_art: f64,
    pub artifact_flag: Option<bool>,
    pub r_sensitivity_flag: Option<bool>,
    pub r_reliability_flag: Option<bool>,
    pub low_eigen_count: f64,
}

/// `trace$diagnosis`, which a fit with `R_finite_diagnostics` has.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackDiagnosis {
    /// `None` without `R_mismatch`, or when no sweep left a row.
    pub iteration: Option<Vec<DiagnosisIteration>>,
    pub last: DiagnosisFinal,
}

/// One row of `trace$cs_sensitivity`: a credible set's Bayes factor attenuation.
#[derive(Clone, Debug, PartialEq)]
pub struct CsSensitivity {
    /// The set's name, `L<effect>`.
    pub cs: String,
    /// The effect, from 1.
    pub effect: i32,
    pub cs_size: i32,
    pub cs_max_bf_attenuation: f64,
    pub cs_weighted_bf_attenuation: f64,
    pub cs_sensitivity_label: Option<String>,
    pub is_sensitive: bool,
    pub threshold: f64,
    /// The variable, from 1.
    pub top_sensitive_variable: Option<i32>,
    pub top_sensitive_variable_name: Option<String>,
    pub top_sensitive_variable_attenuation: f64,
}

/// `fit$trace`, a `susie_track`. Its `diagnosis` and `cs_sensitivity` are `NULL` without
/// `R_finite_diagnostics`.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub alpha: Vec<TrackAlpha>,
    pub effect: Vec<TrackEffect>,
    pub iteration: Vec<TrackIteration>,
    pub diagnosis: Option<TrackDiagnosis>,
    /// `None` without an attenuation summary or without a credible set.
    pub cs_sensitivity: Option<Vec<CsSensitivity>>,
    pub meta: TrackMeta,
}

/// `make_track_snapshot(model, iteration)`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Snapshot {
    alpha: Vec<TrackAlpha>,
    effect: Vec<TrackEffect>,
    iteration: TrackIteration,
}

/// `max.col(m, ties.method = "first")` for one row: the first largest entry, from 0.
fn first_max(x: &[f64]) -> usize {
    let mut at = 0;
    for (c, &b) in x.iter().enumerate().skip(1) {
        if x[at] < b {
            at = c;
        }
    }
    at
}

/// `if (all(is.na(x))) NA_real_ else max(x, na.rm = TRUE)`.
fn max_or_na(x: &[f64]) -> f64 {
    let kept: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if kept.is_empty() {
        NA_REAL
    } else {
        r_max(&kept)
    }
}

/// `summarize_track_snapshot` for a model whose alpha has no column names, so that variables are
/// named by their index. `lambda_bias` is `model$lambda_bias`, which only `R_mismatch` sets.
pub(crate) fn snapshot<P: OracleProfile>(
    model: &Model,
    iteration: Option<usize>,
    lambda_bias: Option<f64>,
) -> Snapshot {
    let lambda_bias = lambda_bias.unwrap_or(NA_REAL);
    let alpha = &model.alpha;
    let (l, p) = (alpha.nrow(), alpha.ncol());
    let iteration = iteration.map(|i| i as i32);
    let (min_max_alpha, min_alpha) = (2.0 / p as f64, 1.0 / p as f64);
    let rows: Vec<Vec<f64>> = (0..l).map(|k| row(alpha, k)).collect();
    let row_max: Vec<f64> = rows.iter().map(|r| r_max(r)).collect();
    let row_keep: Vec<bool> = row_max.iter().map(|&m| m >= min_max_alpha).collect();
    let pip = pip_from_alpha::<P>(alpha.as_ref());

    let above: Vec<f64> = alpha
        .data()
        .iter()
        .map(|&a| f64::from(u8::from(a >= min_alpha)))
        .collect();
    let mass: Vec<f64> = alpha
        .data()
        .iter()
        .zip(&above)
        .map(|(a, m)| a * m)
        .collect();
    let as_mat = |data: Vec<f64>| Mat::from_vec(l, p, data).expect("alpha's shape");
    let n_above = reduce::row_sums::<P>(as_mat(above).as_ref(), false);
    let mass_above = reduce::row_sums::<P>(as_mat(mass).as_ref(), false);

    let mut alpha_rows = Vec::new();
    for k in (0..l).filter(|&k| row_keep[k]) {
        for (j, &a) in rows[k].iter().enumerate() {
            if a >= min_alpha {
                alpha_rows.push(TrackAlpha {
                    iteration,
                    effect: k as i32 + 1,
                    variable: j as i32 + 1,
                    variable_name: Some((j + 1).to_string()),
                    alpha: a,
                });
            }
        }
    }
    let effect = (0..l)
        .map(|k| {
            let top = first_max(&rows[k]);
            TrackEffect {
                iteration,
                effect: k as i32 + 1,
                v: model.v[k],
                sigma2: model.sigma2,
                lambda_bias,
                effect_lbf: model.lbf[k],
                top_variable: top as i32 + 1,
                top_variable_name: Some((top + 1).to_string()),
                top_alpha: rows[k][top],
                top_lbf: model.lbf_variable.as_ref().get(k, top),
                max_lbf_variable: max_or_na(&row(&model.lbf_variable, k)),
                kept_effect: row_keep[k],
                n_alpha_above_background: n_above[k],
                alpha_mass_above_background: mass_above[k],
                slot_weight: model.slot.as_ref().map(|slot| slot.weights[k]),
                tau2: model
                    .unmappable
                    .tau2()
                    .map(|tau2| if k == 0 { tau2 } else { NA_REAL }),
            }
        })
        .collect();
    let iteration = TrackIteration {
        iteration,
        sigma2: model.sigma2,
        lambda_bias,
        max_alpha: r_max(alpha.data()),
        n_effects_kept: row_keep.iter().filter(|&&k| k).count() as i32,
        n_effects_alpha_gt_half: row_max.iter().filter(|&&m| m > 0.5).count() as i32,
        max_pip: r_max(&pip),
        n_pip_gt_0_1: pip.iter().filter(|&&x| x > 0.1).count() as i32,
        n_alpha_entries: alpha_rows.len() as i32,
    };
    Snapshot {
        alpha: alpha_rows,
        effect,
        iteration,
    }
}

/// `make_susie_track_history(fit)`: the snapshots stacked in order. When the PIPs are named,
/// every variable takes its name from them, and the null column, which has no PIP, takes `NA`.
pub(crate) fn history(
    snapshots: Vec<Snapshot>,
    pip_names: Option<&[String]>,
    pip_len: usize,
    effects: usize,
    niter: Option<i32>,
) -> Track {
    let name = |variable: i32, old: Option<String>| match pip_names {
        Some(names) => names.get(variable as usize - 1).cloned(),
        None => old,
    };
    let mut track = Track {
        alpha: Vec::new(),
        effect: Vec::new(),
        iteration: Vec::new(),
        diagnosis: None,
        cs_sensitivity: None,
        meta: TrackMeta {
            p: pip_len as i32,
            l: effects as i32,
            niter,
            min_max_alpha: 2.0 / pip_len as f64,
            min_alpha: 1.0 / pip_len as f64,
            variable_names: pip_names.map(<[String]>::to_vec),
        },
    };
    for s in snapshots {
        track.alpha.extend(s.alpha.into_iter().map(|mut r| {
            r.variable_name = name(r.variable, r.variable_name.take());
            r
        }));
        track.effect.extend(s.effect.into_iter().map(|mut r| {
            r.top_variable_name = name(r.top_variable, r.top_variable_name.take());
            r
        }));
        track.iteration.push(s.iteration);
    }
    track
}

#[cfg(test)]
mod tests {
    use super::{first_max, max_or_na};
    use crate::rmath::{NA_REAL, is_na};

    #[test]
    fn track_first_max_takes_the_first_of_tied_entries() {
        assert_eq!(first_max(&[0.25, 0.25, 0.25, 0.25]), 0);
        assert_eq!(first_max(&[0.1, 0.4, 0.4, 0.1]), 1);
        assert_eq!(first_max(&[0.5]), 0);
    }

    #[test]
    fn track_max_or_na_skips_missing_values() {
        assert!(is_na(max_or_na(&[NA_REAL, NA_REAL])));
        assert_eq!(max_or_na(&[NA_REAL, -1.5, 2.0]), 2.0);
    }
}
