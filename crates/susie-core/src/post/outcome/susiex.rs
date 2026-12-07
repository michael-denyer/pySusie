//! SuSiEx multi-trait credible-set configuration enumeration and posterior probabilities.
//!
//! Derived from: susieR 2.0.0 `R/susie_post_outcome_configuration.R:425`
//! (`enumerate_cs_tuples`), `:442` (`.susiex_config_logbf`, `susiex_configurations`,
//! `.organize_susiex_output`).

use std::collections::HashSet;

use super::{
    By, MAX_TRAITS, SusiexTuple, View, config_active, intersect, logsum, nonfinite_lbf, positions,
    variant_keys,
};
use crate::data::messages::{Error, stop, unsupported};
use crate::rmath::mat::Mat;
use crate::rmath::matprod::{Operand, crossprod};
use crate::rmath::ops::r_max;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `enumerate_cs_tuples(views, by, cs_only = TRUE)`: the cross product of the views' sets with
/// trait 1 fastest, or under `by = "outcome"` the effects every view has a set for.
fn enumerate_cs_tuples(views: &[View<'_>], by: By) -> Result<Vec<Vec<usize>>, Error> {
    if views.iter().any(|v| v.cs.is_empty()) {
        return Ok(Vec::new());
    }
    match by {
        By::Outcome => {
            let mut seen = HashSet::new();
            Ok(views[0]
                .cs
                .iter()
                .copied()
                .filter(|l| views[1..].iter().all(|v| v.cs.contains(l)) && seen.insert(*l))
                .map(|l| vec![l; views.len()])
                .collect())
        }
        By::Fit => {
            // expand.grid() stops beyond R's vector lengths; the port refuses from 2^31 tuples.
            let total = views
                .iter()
                .try_fold(1usize, |acc, v| acc.checked_mul(v.cs.len()))
                .filter(|&t| i32::try_from(t).is_ok())
                .ok_or_else(|| {
                    unsupported(
                        "susiex over 2^31 or more tuples of credible sets, which expand.grid() \
                         cannot build",
                    )
                })?;
            Ok((0..total)
                .map(|mut i| {
                    views
                        .iter()
                        .map(|v| {
                            let l = v.cs[i % v.cs.len()];
                            i /= v.cs.len();
                            l
                        })
                        .collect()
                })
                .collect())
        }
    }
}

/// `.susiex_config_logbf`: the log Bayes factor of one configuration of active traits, from the
/// variants every active trait has, each with prior weight `1 / variant_space_size`.
fn config_logbf<P: OracleProfile>(
    active: &[usize],
    tuple: &[usize],
    views: &[View<'_>],
    keys: &[&[String]],
    log_space: f64,
) -> Result<f64, Error> {
    let Some((&first, rest)) = active.split_first() else {
        return Ok(0.0);
    };
    let first_keys: Vec<&str> = keys[first].iter().map(String::as_str).collect();
    // Reduce(intersect, ...) of one vector is the vector itself, repeats and all.
    let common = rest
        .iter()
        // lint-allow(iter-reductions): R's Reduce(intersect, ...) over variant names, which adds nothing up.
        .fold(first_keys, |common, &n| intersect(&common, keys[n]));
    if common.is_empty() {
        return Ok(f64::NEG_INFINITY);
    }
    let mut logbf = vec![-log_space; common.len()];
    for &n in active {
        let lbf = views[n].lbf;
        for (acc, j) in logbf.iter_mut().zip(positions(&common, keys[n])) {
            let value = lbf.get(tuple[n], j);
            if !value.is_finite() {
                return Err(nonfinite_lbf());
            }
            *acc += value;
        }
    }
    Ok(logsum::<P>(&logbf))
}

pub(super) fn susiex_configurations<P: OracleProfile>(
    views: &[View<'_>],
    by: By,
    prob_thresh: f64,
) -> Result<Vec<SusiexTuple>, Error> {
    let n = views.len();
    if n > MAX_TRAITS {
        return Err(stop(format!(
            "susiex: N = {n} traits exceeds the safety ceiling ({MAX_TRAITS}); 2^N enumeration \
             would be too large."
        )));
    }
    let tuples = enumerate_cs_tuples(views, by)?;
    if tuples.is_empty() {
        return Ok(Vec::new());
    }
    let keys = variant_keys(views)?;
    let space: HashSet<&str> = keys
        .iter()
        .flat_map(|k| k.iter().map(String::as_str))
        .collect();
    let log_space = (space.len() as f64).ln();
    let n_configs = 1usize << n;
    // as.matrix(expand.grid(rep(list(c(0L, 1L)), N))), as the double matrix crossprod reads.
    let mut configs = Mat::zeros(n_configs, n);
    for t in 0..n {
        for m in 0..n_configs {
            if config_active(m, t) {
                configs.data_mut()[t * n_configs + m] = 1.0;
            }
        }
    }
    let configs_active: Vec<Vec<usize>> = (0..n_configs)
        .map(|m| (0..n).filter(|&t| config_active(m, t)).collect())
        .collect();

    let mut out = Vec::with_capacity(tuples.len());
    'tuples: for tuple in tuples {
        for t in 0..n {
            if views[t].alpha_row_is_zero(tuple[t])? {
                continue 'tuples;
            }
        }
        let logbf_conf: Vec<f64> = configs_active
            .iter()
            .map(|active| config_logbf::<P>(active, &tuple, views, &keys, log_space))
            .collect::<Result<_, _>>()?;
        let logbf_trait = (0..n).map(|t| logbf_conf[1 << t]).collect();
        let maxlog = r_max(&logbf_conf);
        let unnormalized: Vec<f64> = logbf_conf.iter().map(|&l| (l - maxlog).exp()).collect();
        let total = reduce::sum::<P>(&unnormalized, false);
        let config_prob: Vec<f64> = unnormalized.iter().map(|&p| p / total).collect();
        let marginal = crossprod::<P>(
            Operand::Matrix(configs.as_ref()),
            Operand::Vector(&config_prob),
            1,
        )
        .expect("configs has one row per configuration");
        let marginal_prob = marginal.into_vec();
        out.push(SusiexTuple {
            active: marginal_prob.iter().map(|&p| p >= prob_thresh).collect(),
            cs_indices: tuple,
            logbf_trait,
            config_prob,
            marginal_prob,
        });
    }
    // .organize_susiex_output names the rows of each config_summary by trait, and data.frame()
    // stops on repeated row names.
    let mut seen = HashSet::new();
    if !out.is_empty() && !views.iter().all(|v| seen.insert(v.name.as_str())) {
        return Err(unsupported(
            "susiex with two traits of one name, where susieR fails in data.frame() with \
             \"duplicate row.names\"",
        ));
    }
    Ok(out)
}
