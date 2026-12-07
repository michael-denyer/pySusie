//! The `susie_get_*` getters other than credible sets and PIPs.
//!
//! Derived from: susieR 2.0.0 `R/susie_get_functions.R:100` (`susie_get_objective`), `:115`
//! (`susie_get_posterior_mean`), `:137` (`susie_get_posterior_sd`), `:161` (`susie_get_niter`),
//! `:169` (`susie_get_prior_variance`), `:177` (`susie_get_residual_variance`), `:187`
//! (`susie_get_lfsr`), and `R/susie_utils.R:70` (`assume_unit_scale`).
//!
//! `get_slot_weights` gives every effect weight 1 for a fit without slot weights.

use super::{FitView, Messages, PostError, hint};
use crate::data::Message;
use crate::data::messages::sqrt_warned;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::pnorm::pnorm;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `assume_unit_scale(scale)`: the scale, or 1 with a hint when the fit has none.
pub(crate) fn assume_unit_scale<'a>(scale: Option<&'a [f64]>, msgs: &mut Messages) -> &'a [f64] {
    match scale {
        Some(s) => s,
        None => {
            hint(
                msgs,
                "X_column_scale_factors is missing; assuming 1. This is expected for susie_rss() \
                 fits, which are fit on z-scores. If this fit came from individual-level data \
                 with standardize = TRUE, the returned values are on the standardized scale and \
                 are NOT per-allele effects.",
            );
            &[1.0]
        }
    }
}

/// R's vector division recycles the shorter operand and warns on a partial repeat.
pub(crate) fn divide_recycled(x: &mut Vec<f64>, scale: &[f64], msgs: &mut Messages) {
    let n = x.len();
    let m = scale.len();
    if n == 0 || m == 0 {
        x.clear();
        return;
    }
    if !n.max(m).is_multiple_of(n.min(m)) {
        msgs.push(Message::r_warning(
            "longer object length is not a multiple of shorter object length",
        ));
    }
    x.reserve(m.saturating_sub(n));
    for j in n..m {
        x.push(x[j - n]);
    }
    for (v, s) in x.iter_mut().zip(scale.iter().cycle()) {
        *v /= s;
    }
}

/// `which(res$V > prior_tol)`, or every effect when `V` is not numeric. A `V` longer than alpha
/// can name a row past its last, where R's `M[include_idx, , drop = FALSE]` stops.
fn included(fit: &FitView<'_>, prior_tol: f64) -> Result<Vec<usize>, PostError> {
    let rows: Vec<usize> = match fit.v {
        Some(v) => (0..v.len()).filter(|&l| v[l] > prior_tol).collect(),
        None => (0..fit.alpha.nrow()).collect(),
    };
    if rows.iter().any(|&l| l >= fit.alpha.nrow()) {
        return Err(PostError::ColSumsSubscript);
    }
    Ok(rows)
}

/// `colSums(M[rows, , drop = FALSE])` in R's `long double`, where `entry(l, j)` gives `M[l, j]`.
fn col_sums_of<P: OracleProfile>(
    rows: &[usize],
    p: usize,
    entry: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    let k = rows.len();
    let mut data = vec![0.0; k * p];
    for j in 0..p {
        for (r, &l) in rows.iter().enumerate() {
            data[r + j * k] = entry(l, j);
        }
    }
    reduce::col_sums::<P>(MatRef::new(k, p, &data).expect("k by p"), false)
}

/// `susie_get_posterior_mean(res, prior_tol)`.
pub fn posterior_mean<P: OracleProfile>(
    fit: &FitView<'_>,
    prior_tol: f64,
    msgs: &mut Messages,
) -> Result<Vec<f64>, PostError> {
    let rows = included(fit, prior_tol)?;
    let p = fit.mu.ncol();
    if rows.is_empty() {
        return Ok(vec![0.0; p]);
    }
    let mut b = col_sums_of::<P>(&rows, p, |l, j| {
        fit.slot_weight(l) * fit.alpha.get(l, j) * fit.mu.get(l, j)
    });
    let scale = assume_unit_scale(fit.x_column_scale_factors, msgs);
    divide_recycled(&mut b, scale, msgs);
    Ok(b)
}

/// `susie_get_posterior_sd(res, prior_tol)`.
pub fn posterior_sd<P: OracleProfile>(
    fit: &FitView<'_>,
    prior_tol: f64,
    msgs: &mut Messages,
) -> Result<Vec<f64>, PostError> {
    let rows = included(fit, prior_tol)?;
    let p = fit.mu.ncol();
    if rows.is_empty() {
        return Ok(vec![0.0; p]);
    }
    let mut s = col_sums_of::<P>(&rows, p, |l, j| {
        let a = fit.slot_weight(l) * fit.alpha.get(l, j);
        let m = a * fit.mu.get(l, j);
        a * fit.mu2.get(l, j) - m * m
    });
    sqrt_warned(&mut s, msgs);
    let scale = assume_unit_scale(fit.x_column_scale_factors, msgs);
    divide_recycled(&mut s, scale, msgs);
    Ok(s)
}

/// `susie_get_lfsr(res)`: per effect, one minus the alpha-weighted probability of the correct
/// sign, from `pnorm(0, mu, sqrt(mu2 - mu^2))`. A point mass at zero counts as sign 0.
pub fn lfsr<P: OracleProfile>(fit: &FitView<'_>, msgs: &mut Messages) -> Vec<f64> {
    let (l_count, p) = (fit.mu.nrow(), fit.mu.ncol());
    let mu = fit.mu.data();
    let mu2 = fit.mu2.data();
    let mut sd: Vec<f64> = mu.iter().zip(mu2).map(|(&m, &m2)| m2 - m * m).collect();
    sqrt_warned(&mut sd, msgs);
    let (nonpositive, nans) = pnorm::<P>(&[0.0], mu, &sd, true, false);
    if nans {
        msgs.push(Message::r_warning("NaNs produced"));
    }
    let mut weighted = vec![0.0; l_count * p];
    for (k, w) in weighted.iter_mut().enumerate() {
        let a = nonpositive[k];
        let b = 1.0 - a;
        // pmax(a, b): b replaces a when it is NaN, or when both are numbers and b is larger.
        let mut correct = if b.is_nan() || (!a.is_nan() && b > a) {
            b
        } else {
            a
        };
        if mu[k] == 0.0 && mu2[k] == 0.0 {
            correct = 0.0;
        }
        *w = fit.alpha.data()[k] * correct;
    }
    let rows = reduce::row_sums::<P>(
        Mat::from_vec(l_count, p, weighted)
            .expect("L by p")
            .as_ref(),
        false,
    );
    rows.into_iter().map(|s| 1.0 - s).collect()
}

/// `susie_get_objective(res, last_only, warning_tol)`: the last ELBO, or all of them. Warns
/// "Objective is decreasing" when any step falls by more than `warning_tol`.
pub fn objective_from_elbo(
    elbo: &[f64],
    last_only: bool,
    warning_tol: f64,
    msgs: &mut Messages,
) -> Result<Vec<f64>, PostError> {
    // all(diff(elbo) >= -warning_tol): FALSE beats NA, NA beats TRUE.
    let (mut any_false, mut any_na) = (false, false);
    for w in elbo.windows(2) {
        let d = w[1] - w[0];
        match d.partial_cmp(&-warning_tol) {
            None => any_na = true,
            Some(std::cmp::Ordering::Less) => any_false = true,
            _ => {}
        }
    }
    if any_false {
        super::warn(msgs, "Objective is decreasing");
    } else if any_na {
        return Err(PostError::MissingValue);
    }
    Ok(if last_only {
        elbo.last().map(|&e| vec![e]).unwrap_or_default()
    } else {
        elbo.to_vec()
    })
}

#[cfg(all(test, oracle_profile, not(kani)))]
mod tests {
    use super::*;
    use crate::post::samples::posterior_samples;
    use crate::rmath::profile::Host as P;
    use crate::rmath::rng::MersenneTwister;

    /// One effect over two variables, `alpha = (0.5, 0.5)`, `mu = (1, 2)`, `mu2 = (2, 5)`.
    fn one_effect(v: &[f64]) -> FitView<'_> {
        let mut view = FitView::from_effects(
            MatRef::new(1, 2, &[0.5, 0.5]).unwrap(),
            MatRef::new(1, 2, &[1.0, 2.0]).unwrap(),
            MatRef::new(1, 2, &[2.0, 5.0]).unwrap(),
        )
        .unwrap();
        view.v = Some(v);
        view.sigma2 = 1.0;
        view
    }

    /// susieR 2.0.0: `which(V > prior_tol)` ranges over `V`, so a `V` longer than alpha can name a
    /// row past its last, and the getters stop at the subscript. `colSums` is an S4 generic once
    /// Matrix is loaded, so the mean and SD stop inside its method dispatch.
    #[test]
    fn a_v_entry_past_alphas_rows_stops_the_getters_as_r_does() {
        let colsums = "error in evaluating the argument 'x' in selecting a method for function \
                       'colSums': subscript out of bounds";
        for v in [[1.0, 1.0], [0.0, 1.0]] {
            let fit = one_effect(&v);
            let mean = posterior_mean::<P>(&fit, 1e-9, &mut Messages::new());
            assert_eq!(mean.unwrap_err().to_string(), colsums, "mean, V = {v:?}");
            let sd = posterior_sd::<P>(&fit, 1e-9, &mut Messages::new());
            assert_eq!(sd.unwrap_err().to_string(), colsums, "sd, V = {v:?}");
        }
        let fit = one_effect(&[1.0, 0.0]);
        let mean = posterior_mean::<P>(&fit, 1e-9, &mut Messages::new());
        assert_eq!(mean.unwrap(), [0.5, 1.0]);
        let sd = posterior_sd::<P>(&fit, 1e-9, &mut Messages::new());
        assert_eq!(sd.unwrap(), [0.75f64.sqrt(), 1.5f64.sqrt()]);
    }

    /// susieR 2.0.0 after `set.seed(1)`: `V = c(1, 0)` draws `b = (0, 1.6737666392943507)`.
    /// `V = c(1, 1)` draws for effect 1, then stops at `pip[2, ]`, leaving the generator where
    /// the one-effect draw does; `V = c(0, 1)` stops before any draw.
    #[test]
    fn a_v_entry_past_alphas_rows_stops_the_samples_as_r_does() {
        let draw = |v: &[f64]| {
            let mut rng = MersenneTwister::set_seed(1);
            let got = posterior_samples::<P>(&one_effect(v), 1, &mut rng, &mut Messages::new());
            (got, rng.state())
        };
        let (drawn, after_one) = draw(&[1.0, 0.0]);
        assert_eq!(drawn.unwrap().b.data(), [0.0, 1.6737666392943507]);
        let (stopped, after_stop) = draw(&[1.0, 1.0]);
        assert_eq!(stopped.unwrap_err().to_string(), "subscript out of bounds");
        assert_eq!(after_stop, after_one);
        let (stopped, untouched) = draw(&[0.0, 1.0]);
        assert_eq!(stopped.unwrap_err().to_string(), "subscript out of bounds");
        assert_eq!(untouched, MersenneTwister::set_seed(1).state());
    }
}
