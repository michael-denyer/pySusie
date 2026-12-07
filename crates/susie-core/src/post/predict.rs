//! `coef.susie` and `predict.susie`, and the opening `predict.mr.ash` shares with it.
//!
//! Derived from: susieR 2.0.0 `R/predict.susie.R` (`coef.susie`, `predict.susie`),
//! `R/mr.ash.R:443-446` (`predict.mr.ash`) and `R/generic_methods.R:128` (`get_total_effect`),
//! which adds the unmappable effects `theta` of a SuSiE-inf fit.

use super::getters::{assume_unit_scale, divide_recycled};
use super::{FitView, Messages, PostError, hint};
use crate::data::robj::{RArg, match_choice};
use crate::rmath::mat::MatRef;
use crate::rmath::matprod::{self, Operand};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `coef(fit)`: the intercept, or 0 with a hint when it is NULL or NA, then the summed effects
/// over every row of alpha, divided by the column scale factors.
pub fn coef<P: OracleProfile>(fit: &FitView<'_>, msgs: &mut Messages) -> Vec<f64> {
    let scale = assume_unit_scale(fit.x_column_scale_factors, msgs);
    let (l_count, p) = (fit.alpha.nrow(), fit.alpha.ncol());
    let products: Vec<f64> = fit
        .alpha
        .data()
        .iter()
        .zip(fit.mu.data())
        .enumerate()
        .map(|(k, (&a, &m))| fit.slot_weight(k % l_count) * a * m)
        .collect();
    let mut total =
        reduce::col_sums::<P>(MatRef::new(l_count, p, &products).expect("L by p"), false);
    if let Some(theta) = fit.theta {
        for (t, th) in total.iter_mut().zip(theta) {
            *t += th;
        }
    }
    divide_recycled(&mut total, scale, msgs);
    let intercept = match fit.intercept {
        Some(b) if !b.is_nan() => b,
        _ => {
            hint(
                msgs,
                "Intercept is missing or NA; returning 0. susie_rss() fits have no intercept \
                 (Zou et al. 2022).",
            );
            0.0
        }
    };
    std::iter::once(intercept).chain(total).collect()
}

/// `predict(fit, newx, type)`'s `type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictType {
    Response,
    Coefficients,
}

impl PredictType {
    /// The two statements `predict.susie` and `predict.mr.ash` open with: `match.arg(type)`,
    /// then the stop on a `newx` given with `type = "coefficients"`. R runs both before it
    /// reads `newx`, so a caller runs this before converting it.
    pub fn matched(type_: &RArg, newx_given: bool) -> Result<PredictType, PostError> {
        let at = match_choice(type_, &["response", "coefficients"])
            .map_err(|e| PostError::MatchArg(e.to_string()))?;
        let kind = [PredictType::Response, PredictType::Coefficients][at];
        if kind == PredictType::Coefficients && newx_given {
            return Err(PostError::NewxWithCoefficients);
        }
        Ok(kind)
    }
}

/// `predict.susie(object, newx)` after its opening, [`PredictType::matched`], gave
/// `"response"`; `"coefficients"` is [`coef`]. Without `newx` the response is `fit$fitted`,
/// which is `None` for a summary-statistics fit. With `newx` it is
/// `intercept + newx %*% coef(fit)[-1]`, or the product alone, with a hint, when the intercept
/// is NA.
pub fn predict<P: OracleProfile>(
    fit: &FitView<'_>,
    newx: Option<MatRef<'_>>,
    msgs: &mut Messages,
) -> Result<Option<Vec<f64>>, PostError> {
    predict_with_operand::<P>(fit, newx.map(Operand::Matrix), msgs)
}

/// Predict with either a matrix or a vector, preserving R's dimension inference for `%*%`.
pub fn predict_with_operand<P: OracleProfile>(
    fit: &FitView<'_>,
    newx: Option<Operand<'_>>,
    msgs: &mut Messages,
) -> Result<Option<Vec<f64>>, PostError> {
    let Some(newx) = newx else {
        return Ok(fit.fitted.map(<[f64]>::to_vec));
    };
    let intercept = fit.intercept.ok_or(PostError::ArgumentLengthZero)?;
    if intercept.is_nan() {
        hint(msgs, "The prediction assumes intercept = 0.");
    }
    let b = coef::<P>(fit, msgs);
    let coefs = Some(Operand::Vector(&b[1..]));
    // lint-allow(iter-reductions): `Product` names R's %*% in rmath::matprod.
    let op = matprod::Product::MatProd;
    // lint-allow(iter-reductions): R's newx %*% coef, not an iterator reduction.
    let product = matprod::product::<P>(op, newx, coefs, 1);
    let mut y = product.map_err(|_| PostError::NonConformable)?.z.into_vec();
    if !intercept.is_nan() {
        for v in &mut y {
            *v += intercept;
        }
    }
    Ok(Some(y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(values: &[&str]) -> RArg {
        RArg::Character(values.iter().map(|v| Some((*v).to_owned())).collect())
    }

    fn stop_text(r: Result<PredictType, PostError>) -> String {
        match r {
            Err(e) => e.to_string(),
            Ok(kind) => panic!("expected an R stop, got {kind:?}"),
        }
    }

    #[test]
    fn matched_runs_r_s_opening_in_r_s_order() {
        assert_eq!(
            PredictType::matched(&strings(&["response"]), true),
            Ok(PredictType::Response)
        );
        assert_eq!(
            PredictType::matched(&strings(&["coef"]), false),
            Ok(PredictType::Coefficients)
        );
        assert_eq!(
            stop_text(PredictType::matched(&strings(&["coefficients"]), true)),
            "Do not supply newx when predicting coefficients"
        );
        // match.arg stops first, whatever newx is.
        assert_eq!(
            stop_text(PredictType::matched(&strings(&["bogus"]), true)),
            "'arg' should be one of \u{201c}response\u{201d}, \u{201c}coefficients\u{201d}"
        );
    }

    #[test]
    fn matched_takes_type_as_match_arg_does() {
        // NULL and the default vector are the first choice.
        for default in [RArg::Null, strings(&["response", "coefficients"])] {
            assert_eq!(
                PredictType::matched(&default, false),
                Ok(PredictType::Response)
            );
        }
        assert_eq!(
            stop_text(PredictType::matched(&RArg::Numeric(vec![1.0]), false)),
            "'arg' must be NULL or a character vector"
        );
        for not_one in [strings(&["coefficients", "response"]), strings(&[])] {
            assert_eq!(
                stop_text(PredictType::matched(&not_one, false)),
                "'arg' must be of length 1"
            );
        }
        assert_eq!(
            stop_text(PredictType::matched(&RArg::Character(vec![None]), false)),
            "'arg' should be one of \u{201c}response\u{201d}, \u{201c}coefficients\u{201d}"
        );
    }
}
