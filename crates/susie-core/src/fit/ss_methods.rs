//! The methods of sufficient-statistics data, which `susie_ss` and `susie_rss` share: the
//! products with `XtX`, the residuals, the expected squared residuals and the prior check.
//!
//! Derived from: susieR 4134b03 `R/sufficient_stats_methods.R` (`get_var_y.ss`,
//! `initialize_fitted.ss`, `validate_prior.ss`, `compute_residuals.ss`, `compute_kl.ss`,
//! `get_ER2.ss`, `update_fitted_values.ss`) and `R/susie_utils.R` (`compute_Rv`, `compute_BR`),
//! outside SuSiE-inf and finite-reference inflation.

use super::elbo::{hadamard, sum_product};
use super::finalize::sparse_effect;
use super::ibss::{
    DataMethods, Model, Passes, SerContext, row, same_bits, set_row, slot_weighted_mean,
};
use super::mismatch::Reference;
use super::ser::{self, SerInput, SerOutput, r_max};
use crate::data::messages::{na_condition, stop, warn_sqrt};
use crate::data::params::Params;
use crate::data::ss::bitwise_symmetric;
use crate::data::{Error, Message, Predictor, RssData, SsData};
use crate::rmath::blas;
use crate::rmath::mat::Mat;
use crate::rmath::matprod::{
    Operand, Scanned, crossprod, matprod, may_have_nan_or_inf, tcrossprod,
};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// The `ss` data object with what its methods read on every call.
pub(crate) struct Ss<'a> {
    data: &'a SsData<'a>,
    rss: Option<&'a RssData<'a>>,
    /// `XtX` or the factor matrix `X`, which every product multiplies by.
    pm: Scanned<'a>,
    threads: usize,
    /// Whether row l of `compute_BR(data, B)` holds the bits of `compute_Rv(data, B[l, ])`: with
    /// the factor matrix, or an `XtX` whose mirrored entries are bit for bit equal. The
    /// standardized `XtX` of `susie_ss`, `t((1 / csd) * XtX) / csd`, usually is not.
    rows_are_products: bool,
}

impl<'a> Ss<'a> {
    pub(crate) fn new(data: &'a SsData<'a>) -> Ss<'a> {
        let max = blas::max_threads();
        let pm = data.predictor.matrix();
        Ss {
            data,
            rss: None,
            pm: Scanned::new(pm.view()),
            threads: blas::threads_for(pm.nrow() * pm.ncol(), max),
            rows_are_products: match &data.predictor {
                Predictor::X(_) => true,
                Predictor::XtX(xtx) => bitwise_symmetric(xtx.view()),
            },
        }
    }

    pub(crate) fn with_rss(rss: &'a RssData<'a>) -> Ss<'a> {
        let mut ss = Ss::new(&rss.ss);
        ss.rss = Some(rss);
        ss
    }

    /// `compute_BR(data, B)`, L by p: `B %*% XtX`, or `(B %*% t(X)) %*% X` with the factor
    /// matrix.
    fn br<P: OracleProfile>(&self, b: &Mat) -> Mat {
        let b = Operand::Matrix(b.as_ref());
        let pm = Operand::Scanned(self.pm);
        match &self.data.predictor {
            Predictor::XtX(_) => matprod::<P>(b, pm, self.threads),
            Predictor::X(_) => {
                let bxt =
                    tcrossprod::<P>(b, pm, self.threads).expect("B has one column per variable");
                matprod::<P>(Operand::Matrix(bxt.as_ref()), pm, self.threads)
            }
        }
        .expect("B has one column per variable")
    }
}

impl DataMethods for Ss<'_> {
    type Raw = ();

    const KEEPS_PRODUCTS: bool = true;

    fn n(&self) -> f64 {
        self.data.n.value()
    }

    fn mismatch_ref(&self) -> Option<Reference<'_>> {
        self.rss.map(Reference::Single)
    }

    fn predictor_weights(&self) -> &[f64] {
        &self.data.d.data
    }

    /// `compute_Rv(data, v)`: `as.vector(XtX %*% v)`, or `as.vector(crossprod(X, X %*% v))` with
    /// the factor matrix.
    fn multiply<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        let v = Operand::Vector(b);
        let pm = Operand::Scanned(self.pm);
        match &self.data.predictor {
            Predictor::XtX(_) => matprod::<P>(pm, v, self.threads),
            Predictor::X(_) => {
                let xv = matprod::<P>(pm, v, self.threads).expect("v has one entry per variable");
                crossprod::<P>(pm, Operand::Matrix(xv.as_ref()), self.threads)
            }
        }
        .expect("v has one entry per variable")
        .data()
        .to_vec()
    }

    /// `Xty - XtXr_without_l`, and on the ash path `Xty - XtX_theta - XtXr_without_l`.
    fn residuals<P: OracleProfile>(
        &self,
        fitted_without_l: &[f64],
        theta_fit: Option<&[f64]>,
    ) -> (Vec<f64>, ()) {
        let xty = self.data.xty.data.iter();
        let residuals = match theta_fit {
            Some(t) => xty
                .zip(t)
                .zip(fitted_without_l)
                .map(|((y, t), f)| y - t - f)
                .collect(),
            None => xty.zip(fitted_without_l).map(|(y, f)| y - f).collect(),
        };
        (residuals, ())
    }

    /// `model$yy_residual`: `yty - 2 sum(b Xty) + sum(b XtXr)` for `b`, the total effect without
    /// effect l, floored at machine epsilon.
    fn nig_yy<P: OracleProfile>(&self, at: &SerContext<'_>, _raw: &()) -> (f64, bool) {
        let b_minus_l: Vec<f64> = sparse_effect::<P>(at.model)
            .iter()
            .zip(slot_weighted_mean(at.model, at.l))
            .map(|(t, b)| t - b)
            .collect();
        let yy = self.data.yty - 2.0 * sum_product::<P>(&b_minus_l, &self.data.xty.data)
            + sum_product::<P>(&b_minus_l, at.fitted_without_l);
        (r_max(&[yy, f64::EPSILON]), true)
    }

    fn kl<P: OracleProfile>(
        &self,
        input: &SerInput<'_>,
        out: &SerOutput,
        _raw: &(),
        _product: &[f64],
    ) -> (f64, Option<&'static str>) {
        (ser::gaussian_ser_kl::<P>(input, out), None)
    }

    fn er2<P: OracleProfile>(
        &self,
        model: &Model,
        kept: &[Option<Vec<f64>>],
        passes: &mut Passes,
    ) -> f64 {
        let b = hadamard(&model.alpha, &model.mu);
        let postb2 = hadamard(&model.alpha, &model.mu2);
        // betabar <- colSums(sw * B), each effect's mean scaled by its slot weight.
        let sw = model.slot.as_ref().map(|slot| &slot.weights[..]);
        let betabar = match sw {
            Some(sw) => {
                let mut weighted = b.clone();
                let l = weighted.nrow();
                for (k, v) in weighted.data_mut().iter_mut().enumerate() {
                    *v *= sw[k % l];
                }
                reduce::col_sums::<P>(weighted.as_ref(), false)
            }
            None => reduce::col_sums::<P>(b.as_ref(), false),
        };
        // Row l of compute_BR(data, B) is the product of effect l's posterior mean, which that
        // effect's update kept, when both sum the same terms in the same order. That needs a
        // bitwise symmetric XtX (or the factor matrix), and R's NaN-or-infinite test passing
        // on B and on each of its rows: a failure sends all of B %*% XtX down R's long double
        // loop, but only the failing row's own product.
        let row_is_finite = |l: usize| !may_have_nan_or_inf(&row(&b, l));
        let rows = if self.rows_are_products
            && !may_have_nan_or_inf(b.data())
            && (0..b.nrow()).all(row_is_finite)
        {
            kept.iter()
                .map(Option::as_deref)
                .collect::<Option<Vec<_>>>()
        } else {
            None
        };
        let mut br = match rows {
            Some(rows) => {
                let mut br = Mat::zeros(b.nrow(), b.ncol());
                for (l, product) in rows.iter().enumerate() {
                    set_row(&mut br, l, product);
                }
                debug_assert!(
                    same_bits(br.data(), self.br::<P>(&b).data()),
                    "the kept products differ from compute_BR"
                );
                passes.reused += 1;
                br
            }
            None => {
                passes.computed += 1;
                self.br::<P>(&b)
            }
        };
        for (v, b) in br.data_mut().iter_mut().zip(b.data()) {
            *v *= b;
        }
        passes.computed += 1;
        let per_slot_xb2 = reduce::row_sums::<P>(br.as_ref(), false);
        let per_slot_eb2 = matprod::<P>(
            Operand::Matrix(postb2.as_ref()),
            Operand::Vector(self.predictor_weights()),
            self.threads,
        )
        .expect("one predictor weight per variable");
        // sum(sw^2 * per_slot_XB2) and sum(sw * per_slot_Eb2).
        let (xb2, eb2) = match sw {
            Some(sw) => (
                (0..sw.len())
                    .map(|l| sw[l] * sw[l] * per_slot_xb2[l])
                    .collect(),
                (0..sw.len())
                    .map(|l| sw[l] * per_slot_eb2.data()[l])
                    .collect(),
            ),
            None => (per_slot_xb2, per_slot_eb2.data().to_vec()),
        };
        self.data.yty - 2.0 * sum_product::<P>(&betabar, &self.data.xty.data)
            + sum_product::<P>(&betabar, &self.multiply::<P>(&betabar))
            - reduce::sum::<P>(&xb2, false)
            + reduce::sum::<P>(&eb2, false)
    }

    /// `validate_prior.ss`: with `check_prior`, stops when a prior variance exceeds
    /// `100 * max(z^2)` for the marginal z-scores at the current residual variance.
    fn validate_prior(
        &self,
        params: &Params,
        model: &Model,
        log: &mut Vec<Message>,
    ) -> Result<(), Error> {
        if params.check_prior != Some(true) {
            return Ok(());
        }
        check_prior(&self.data.xty.data, self.predictor_weights(), model, log)
    }
}

/// The test of `validate_prior.ss` under `check_prior`, from `data$Xty` and the model's
/// predictor weights.
pub(crate) fn check_prior(
    xty: &[f64],
    weights: &[f64],
    model: &Model,
    log: &mut Vec<Message>,
) -> Result<(), Error> {
    warn_sqrt(weights.iter().map(|&w| model.sigma2 / w), log);
    let abs_z: Vec<f64> = xty
        .iter()
        .zip(weights)
        .map(|(&xty, &w)| (xty / w) / (model.sigma2 / w).sqrt())
        .filter(|z| !z.is_nan() || crate::rmath::is_na(*z))
        .map(f64::abs)
        .collect();
    // max() of no values warns and returns -Inf, so no prior variance exceeds the limit.
    let zm = if abs_z.is_empty() {
        log.push(Message::r_warning(
            "no non-missing arguments to max; returning -Inf",
        ));
        f64::NEG_INFINITY
    } else {
        r_max(&abs_z)
    };
    let limit = 100.0 * (zm * zm);
    if model.v.iter().any(|&v| v > limit) {
        return Err(stop(
            "Estimated prior variance is unreasonably large.\nThis usually caused by mismatch \
             between the summary statistics and the R matrix.\nPlease check the input.",
        ));
    }
    if !model.v.is_empty() && (limit.is_nan() || model.v.iter().any(|v| v.is_nan())) {
        return Err(na_condition());
    }
    Ok(())
}

#[cfg(all(test, oracle_profile))]
mod tests {
    use std::borrow::Cow;

    use super::*;
    use crate::data::{ColMeans, Matrix, RNum, Vector};
    use crate::rmath::profile::Host as P;

    const SUBNORMAL: f64 = 5e-324;

    fn data(predictor: Predictor<'static>) -> SsData<'static> {
        let p = predictor.matrix().ncol();
        SsData {
            predictor,
            d: Vector::new(vec![1.0; p]),
            scale: Vector::new(vec![1.0; p]),
            xty: Vector::new(vec![0.0; p]),
            yty: 1.0,
            n: RNum::Dbl(10.0),
            p: RNum::Dbl(p as f64),
            x_colmeans: ColMeans::Na(p),
            y_mean: None,
        }
    }

    /// An exactly symmetric p by p matrix with zeros, signed zeros, subnormals and a diagonal
    /// that is not 1.
    fn symmetric(p: usize) -> Vec<f64> {
        let pool = [2.5, 0.0, -0.0, SUBNORMAL, -0.125, 1.0e-200, 0.3, -7.0];
        let mut xtx = vec![0.0; p * p];
        for j in 0..p {
            for i in 0..=j {
                let v = pool[(i * 3 + j) % pool.len()];
                xtx[i + j * p] = v;
                xtx[j + i * p] = v;
            }
        }
        xtx
    }

    /// Effects with zeros, signed zeros, subnormals and ordinary values, L by p.
    fn effects(l: usize, p: usize) -> Mat {
        let pool = [
            0.0,
            -0.0,
            SUBNORMAL,
            -SUBNORMAL,
            0.75,
            -1.5e-3,
            3.0e5,
            1.0 / 3.0,
        ];
        let values = (0..l * p)
            .map(|k| pool[(k * 5 + k / 3) % pool.len()])
            .collect();
        Mat::from_vec(l, p, values).unwrap()
    }

    fn assert_rows_are_products(ss: &Ss<'_>, b: &Mat) {
        assert!(ss.rows_are_products);
        let br = ss.br::<P>(b);
        for l in 0..b.nrow() {
            let product = ss.multiply::<P>(&row(b, l));
            let row = row(&br, l);
            assert!(
                same_bits(&row, &product),
                "row {l}: {row:?} against {product:?}"
            );
        }
    }

    /// Row l of `B %*% XtX` holds the bits of `XtX %*% b_l` for an exactly symmetric `XtX`.
    #[test]
    fn cache_rows_of_b_xtx_are_the_products_of_each_effect() {
        let p = 7;
        let xtx = Matrix::new(p, p, Cow::Owned(symmetric(p)), None).unwrap();
        let data = data(Predictor::XtX(xtx));
        assert_rows_are_products(&Ss::new(&data), &effects(4, p));
    }

    /// Row l of `(B %*% t(X)) %*% X` holds the bits of `crossprod(X, X %*% b_l)`.
    #[test]
    fn cache_rows_of_b_xt_x_are_the_products_of_each_effect() {
        let (n, p) = (3, 7);
        let pool = [1.5, 0.0, -0.0, SUBNORMAL, -0.25, 1.0e-160, 0.7, -3.0, 11.0];
        let x: Vec<f64> = (0..n * p).map(|k| pool[(k * 7 + 2) % pool.len()]).collect();
        let x = Matrix::new(n, p, Cow::Owned(x), None).unwrap();
        let data = data(Predictor::X(x));
        assert_rows_are_products(&Ss::new(&data), &effects(4, p));
    }

    /// One mirrored pair that differs, in value or only in the sign of a zero, turns the reuse of
    /// `compute_BR`'s rows off.
    #[test]
    fn cache_an_asymmetric_xtx_keeps_the_direct_compute_br() {
        let p = 7;
        for (at, value) in [(1, f64::from_bits(2.5f64.to_bits() + 1)), (2, 0.0)] {
            let mut xtx = symmetric(p);
            assert_ne!(xtx[at].to_bits(), value.to_bits());
            xtx[at] = value;
            let xtx = Matrix::new(p, p, Cow::Owned(xtx), None).unwrap();
            let data = data(Predictor::XtX(xtx));
            assert!(!Ss::new(&data).rows_are_products);
        }
    }
}
