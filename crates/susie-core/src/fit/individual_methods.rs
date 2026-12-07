//! The methods of individual-level and trend-filtering data for the IBSS loop.
//!
//! Derived from: susieR 4134b03 `R/individual_data_methods.R` (`get_var_y.individual`,
//! `initialize_susie_model.individual`, `initialize_fitted.individual`,
//! `compute_residuals.individual`, `update_fitted_values.individual`).

use super::design::Design;
use super::elbo::{self, KlInput};
use super::entry::Passes;
use super::ibss::{DataMethods, SerContext};
use super::model::Model;
use super::ser::{SerInput, SerOutput};
use crate::data::IndividualData;
use crate::data::trend::TrendFilterData;
use crate::rmath::profile::OracleProfile;

/// The methods of individual data, dense or trend filtering.
pub(crate) struct Individual<'a> {
    design: Design<'a>,
    y: &'a [f64],
    /// `data$n`.
    n: f64,
    /// The constructor's `attr(X, "d")`.
    predictor_weights: &'a [f64],
}

impl<'a> Individual<'a> {
    pub(crate) fn new(data: &'a IndividualData<'_>) -> Individual<'a> {
        Individual {
            design: Design::new(data),
            y: data.y.values(),
            n: data.n.value(),
            predictor_weights: &data.x_d.data,
        }
    }

    /// The methods of a trend-filtering basis, whose `X` is never formed.
    pub(crate) fn trend(data: &'a TrendFilterData) -> Individual<'a> {
        Individual {
            design: Design::trend(data),
            y: &data.y.data,
            n: data.n.value(),
            predictor_weights: &data.x_d,
        }
    }
}

impl DataMethods for Individual<'_> {
    /// `model$raw_residuals`, `y` minus the fit of the other effects.
    type Raw = Vec<f64>;

    const KEEPS_PRODUCTS: bool = true;

    fn n(&self) -> f64 {
        self.n
    }

    fn predictor_weights(&self) -> &[f64] {
        self.predictor_weights
    }

    fn multiply<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        self.design.xb::<P>(b)
    }

    /// `y - Xr_without_l`, and on the ash path `y - Xr_without_l - X_theta`.
    fn residuals<P: OracleProfile>(
        &self,
        fitted_without_l: &[f64],
        theta_fit: Option<&[f64]>,
    ) -> (Vec<f64>, Vec<f64>) {
        let raw: Vec<f64> = match theta_fit {
            Some(t) => self
                .y
                .iter()
                .zip(fitted_without_l)
                .zip(t)
                .map(|((y, f), t)| y - f - t)
                .collect(),
            None => self
                .y
                .iter()
                .zip(fitted_without_l)
                .map(|(y, f)| y - f)
                .collect(),
        };
        (self.design.xty::<P>(&raw), raw)
    }

    /// `sum(model$raw_residuals^2)`.
    fn nig_yy<P: OracleProfile>(&self, _at: &SerContext<'_>, raw: &Vec<f64>) -> (f64, bool) {
        (elbo::sum_product::<P>(raw, raw), false)
    }

    fn kl<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        out: &SerOutput,
        raw: &Vec<f64>,
        product: &[f64],
    ) -> (f64, Option<&'static str>) {
        let eb2: Vec<f64> = out.alpha.iter().zip(&out.mu2).map(|(a, m)| a * m).collect();
        elbo::kl::<P>(&KlInput {
            lbf: out.lbf_model,
            raw_residuals: raw,
            sigma2: input.residual_variance,
            n: self.n,
            predictor_weights: self.predictor_weights,
            xb: product,
            eb2: &eb2,
        })
    }

    fn er2<P: OracleProfile>(
        &self,
        model: &Model,
        _kept: &[Option<Vec<f64>>],
        passes: &mut Passes,
    ) -> f64 {
        passes.computed += 1;
        // SuSiE-ash measures the residual of y less X_theta.
        let adjusted: Vec<f64>;
        let y = match model.unmappable.ash() {
            Some(state) => {
                adjusted = self
                    .y
                    .iter()
                    .zip(&state.theta_fit)
                    .map(|(y, t)| y - t)
                    .collect();
                &adjusted[..]
            }
            None => self.y,
        };
        elbo::er2::<P>(&self.design, y, model, self.predictor_weights)
    }
}
