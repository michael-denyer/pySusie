//! `susie_rss_lambda(z, R, n, lambda, ...)`: SuSiE on summary statistics under the regularized
//! likelihood `z ~ N(R b, sigma2 R + lambda I)` of Zou et al. (2022), from the eigendecomposition
//! of `R`.
//!
//! Derived from: susieR 4134b03 `R/susie.R` (`susie_rss_lambda`), `R/susie_constructors.R`
//! (`rss_lambda_constructor`) and `R/susie_utils.R` (`low_eigen_projection_fraction`,
//! `check_projection`).
//!
//! With the factor matrix `X` in place of `R`, the decomposition comes from `svd(X)` after
//! `standardize_X`, and `R v` is `crossprod(X, X %*% v)` (`factor.rs`).

mod factor;
mod methods;
#[cfg(all(test, oracle_profile))]
mod tests;

use std::borrow::Cow;

use crate::data::Constructed;
use crate::data::messages::{self, Error, Message, na_condition, r_double_str, stop, unsupported};
pub use crate::data::params::{Lambda, RssLambdaOptions};
use crate::data::params::{Params, ParamsInput, Unmappable, default_l};
use crate::data::robj::{Matrix, RNum, RNumeric, RScalar, Storage, Vector, pad_both_dimnames};
use crate::data::rss::{NonNumericReference, Panel, ReferenceMatrix, adjusted_z};
use crate::data::ss::{
    check_subscripts, is_symmetric, maf_keep, maf_keeps_too_few, pad_null_in_place,
    subset_prior_weights, symmetrized, working_capacity,
};
use crate::data::weights::{normalize_null_weight, normalize_prior_weights};
use crate::fit::elbo::sum_product;
use crate::fit::workhorse::workhorse;
use crate::fit::{FitContext, SusieFit};
use crate::rmath::blas;
use crate::rmath::lapack::{Eigen, eigen_symmetric};
use crate::rmath::mat::Mat;
use crate::rmath::matprod::{Operand, crossprod};
use crate::rmath::profile::OracleProfile;

/// `if (missing(lambda)) stop(...)`, the first statement of `susie_rss_lambda()`
/// (`R/susie.R:969`): R stops on it before it reads any input or matches any option.
pub fn missing_lambda() -> Error {
    stop("susie_rss_lambda() requires lambda.")
}

/// An `R` or `X` argument of `susie_rss_lambda`: one matrix, or a list of panels, on which
/// susieR stops.
#[derive(Clone, Debug, PartialEq)]
pub enum PanelArg<'a> {
    Matrix(Matrix<'a>),
    NonNumeric(NonNumericReference),
    List,
}

impl<'a> From<ReferenceMatrix<'a>> for PanelArg<'a> {
    fn from(matrix: ReferenceMatrix<'a>) -> Self {
        match matrix {
            ReferenceMatrix::Values(matrix) => Self::Matrix(matrix),
            ReferenceMatrix::NonNumeric(meta) => Self::NonNumeric(meta),
        }
    }
}

/// What the likelihood multiplies by: `data$R`, or `data$X`, the factor matrix after the `maf`
/// filter, the null column and `standardize_X`, whose crossproduct stands for `R`.
#[derive(Clone, Debug, PartialEq)]
pub enum Reference<'a> {
    R(Matrix<'a>),
    X(Mat),
}

/// The `data` object of class `rss_lambda`.
#[derive(Clone, Debug, PartialEq)]
pub struct RssLambdaData<'a> {
    /// The z-scores after the PVE adjustment, the `maf` filter and the null column.
    pub z: Vector<'static>,
    pub reference: Reference<'a>,
    pub n: Option<RNum>,
    pub p: RNum,
    pub lambda: f64,
    pub intercept_value: f64,
    pub r_tol: f64,
    pub prior_variance: RNumeric<Vec<f64>>,
    /// `eigen(R, symmetric = TRUE)` with the eigenvalues below `r_tol` set to 0.
    pub eigen: Eigen,
    /// `crossprod(eigen_R$vectors, z)`.
    pub vtz: Vec<f64>,
    /// `max(sum(z^2) - sum(Vtz^2), 0)`.
    pub z_null_norm2: f64,
    /// `params$residual_variance`, which the model starts from.
    pub residual_variance: f64,
}

impl RssLambdaData<'_> {
    pub fn into_owned(self) -> RssLambdaData<'static> {
        RssLambdaData {
            reference: match self.reference {
                Reference::R(r) => Reference::R(r.into_owned()),
                Reference::X(x) => Reference::X(x),
            },
            ..self
        }
    }
}

use crate::rmath::ops::low_eigen_projection_fraction;

fn max_iter_hint() -> Message {
    Message::hint(
        "Setting max_iter = 50 for the SuSiE RSS-lambda model because slow convergence is often \
         a sign of unstable summary-statistics fitting. To disable this message, explicitly set \
         max_iter = 50 or another value in the susie_rss_lambda() call.",
    )
}

/// `rss_lambda_constructor(z, R, X, n = n, lambda = lambda, ...)` as `susie_rss_lambda()` calls
/// it, with exactly one of `r` and `x`.
///
/// `r_eigen` is `eigen(R, symmetric = TRUE)` when the caller already has it. It is used only
/// where the constructor would decompose that same matrix: a symmetric `R` with no `maf`
/// filter and no null column. Otherwise the constructor decomposes what it built, as R does.
pub fn rss_lambda_constructor<'a, P: OracleProfile>(
    z: Option<Vector<'a>>,
    r: Option<PanelArg<'a>>,
    r_eigen: Option<&Eigen>,
    x: Option<PanelArg<'a>>,
    n: Option<RNum>,
    opts: &RssLambdaOptions,
    log: &mut Vec<Message>,
) -> Result<Constructed<RssLambdaData<'a>>, Error> {
    let c = &opts.common;
    let Some(lambda) = opts.lambda else {
        return Err(missing_lambda());
    };
    // resolve_mixture_prior() runs before the constructor, and the constructor's own stops
    // before anything the port refuses: every other residual method ends here in R.
    c.mixture_weights::<P>()?;
    let side = match (r, x) {
        (None, None) => return Err(stop(messages::NEED_R_OR_X)),
        (Some(_), Some(_)) => return Err(stop(messages::R_AND_X)),
        (Some(r), None) => ArgSide::R(r),
        (None, Some(x)) => ArgSide::X(x),
    };
    if !opts.residual_method_is_mle {
        return Err(stop(
            "RSS-lambda supports estimate_residual_method = \"MLE\" only.",
        ));
    }
    let panel = match side {
        ArgSide::R(PanelArg::List) => {
            return Err(stop(
                "rss_lambda_constructor() accepts only a single R matrix.",
            ));
        }
        ArgSide::X(PanelArg::List) => {
            return Err(stop(
                "rss_lambda_constructor() accepts only a single X matrix.",
            ));
        }
        ArgSide::R(PanelArg::Matrix(r)) => Panel::R(ReferenceMatrix::Values(r)),
        ArgSide::X(PanelArg::Matrix(x)) => Panel::X(ReferenceMatrix::Values(x)),
        ArgSide::R(PanelArg::NonNumeric(r)) => Panel::R(ReferenceMatrix::NonNumeric(r)),
        ArgSide::X(PanelArg::NonNumeric(x)) => Panel::X(ReferenceMatrix::NonNumeric(x)),
    };
    if c.unmappable_effects != Unmappable::None {
        return Err(unsupported(
            "unmappable_effects outside susie, susie_ss and susie_rss",
        ));
    }
    let supported = c.check_supported::<P>()?;
    // `susie_rss_lambda()`'s default L sees the caller's R or X.
    let l = c.l.unwrap_or_else(|| {
        default_l(match &panel {
            Panel::R(m) | Panel::X(m) => m.ncol(),
        })
    });
    let max_iter = match c.max_iter {
        Some(m) => m,
        None => {
            log.push(max_iter_hint());
            50.0
        }
    };
    let z = match (z, &panel) {
        (Some(z), _) => z,
        // length(NULL) is 0, so the X route stops on its column check.
        (None, Panel::X(x)) => {
            return Err(stop(format!(
                "The number of columns of X ({}) does not agree with expected (0).",
                x.ncol()
            )));
        }
        (None, Panel::R(_)) => return Err(Error::Invalid("z is required".into())),
    };

    // The PVE adjustment runs only for one finite n above 1; any other n leaves z as it is.
    let mut z = z.into_owned();
    if let Some(n) = n.map(RNum::value).filter(|n| n.is_finite() && *n > 1.0) {
        z = adjusted_z(z, n, opts.z_method, log)?;
    }

    let prior_weights = c.prior_weights.clone();
    let PreparedRoute {
        z,
        null_weight,
        prior_weights,
        reference,
        mut eigen,
    } = match panel {
        Panel::R(r) => r_route::<P>(z, r, r_eigen, prior_weights, opts, log)?,
        Panel::X(x) => factor::x_route::<P>(z, x, prior_weights, opts, log)?,
    };
    let p = z.len();
    let r_tol = opts.r_tol;
    for v in &mut eigen.values {
        if *v < r_tol {
            *v = 0.0;
        }
    }

    let threads = blas::threads_for(p * p, blas::max_threads());
    let vtz = crossprod::<P>(
        Operand::Matrix(eigen.vectors.as_ref()),
        Operand::Vector(&z.data),
        threads,
    )
    .expect("one z-score per variable")
    .into_vec();
    let z2 = sum_product::<P>(&z.data, &z.data);
    let z_null_norm2 = {
        let d = z2 - sum_product::<P>(&vtz, &vtz);
        if d.is_nan() {
            return Err(na_condition());
        }
        if d > 0.0 { d } else { 0.0 }
    };

    let lambda = match lambda {
        Lambda::Value(v) => v,
        Lambda::Estimate => {
            if eigen.values.iter().all(|&v| v > 0.0) {
                0.0
            } else {
                let null = low_eigen_projection_fraction::<P>(
                    &eigen.values,
                    eigen.vectors.as_ref(),
                    &z.data,
                    0.0,
                    0.0,
                );
                null.fraction * z2 / null.low_eigen_count as f64
            }
        }
    };
    // `residual_variance - lambda`, before ibss_initialize() checks the result.
    let residual_variance = match &c.residual_variance {
        None => RNumeric::Dbl(vec![1.0 - lambda]),
        Some(RNumeric::Dbl(given)) => RNumeric::Dbl(given.iter().map(|v| v - lambda).collect()),
        Some(other) => other.clone(),
    };

    let params = Params::new(
        supported,
        c,
        ParamsInput {
            scaled_prior_variance: opts.prior_variance.clone(),
            null_weight,
            max_iter: Some(max_iter),
            standardize: false,
            check_prior: Some(opts.check_prior),
            model_init: c.model_init.clone(),
            residual_variance: Some(residual_variance.clone()),
            residual_variance_upperbound: RScalar::Dbl(1.0),
            ..ParamsInput::from_common(c, l, n.unwrap_or(RNum::Dbl(f64::NAN)), prior_weights)
        },
        log,
    )?;
    // eigen_from_X's `eigen_vectors[, idx]` drops a single column to a vector, and susieR then
    // stops by accident in initialize_susie_model.rss_lambda ("'x' must be an array of at least
    // two dimensions", oracle/probes/rss-lambda-x.R).
    if p == 1 && matches!(reference, Reference::X(_)) {
        return Err(unsupported("susie_rss_lambda with an X of one variable"));
    }

    let p_r = RNum::from_count(p)?;
    Ok(Constructed {
        data: RssLambdaData {
            z,
            reference,
            n,
            p: p_r,
            lambda,
            intercept_value: opts.intercept_value,
            r_tol,
            prior_variance: opts.prior_variance.clone(),
            eigen,
            vtz,
            z_null_norm2,
            // ibss_initialize() stops on a value that is not one number before the model
            // reads it.
            residual_variance: match &residual_variance {
                RNumeric::Dbl(v) if v.len() == 1 => v[0],
                _ => f64::NAN,
            },
        },
        params,
    })
}

/// Which of the two mutually-exclusive panel arguments (`R` or `X`) the caller supplied.
enum ArgSide<'a> {
    R(PanelArg<'a>),
    X(PanelArg<'a>),
}

/// Prepared outputs shared by [`r_route`] and [`factor::x_route`].
pub(super) struct PreparedRoute<'a> {
    pub(super) z: Vector<'static>,
    pub(super) null_weight: Option<f64>,
    pub(super) prior_weights: Vector<'static>,
    pub(super) reference: Reference<'a>,
    pub(super) eigen: Eigen,
}

/// The `R` route of `rss_lambda_constructor`: the checks on `R`, the `maf` filter, the checks on
/// `z`, the null column, the prior weights, and `eigen(R, symmetric = TRUE)` with `check_R` and
/// `check_z`.
fn r_route<'a, P: OracleProfile>(
    mut z: Vector<'static>,
    r: ReferenceMatrix<'a>,
    r_eigen: Option<&Eigen>,
    mut prior_weights: Option<Vector<'static>>,
    opts: &RssLambdaOptions,
    log: &mut Vec<Message>,
) -> Result<PreparedRoute<'a>, Error> {
    let c = &opts.common;
    if r.nrow() != z.len() {
        return Err(stop(format!(
            "The dimension of correlation matrix ({} by {}) does not agree with expected ({} by \
             {}).",
            r.nrow(),
            r.ncol(),
            z.len(),
            z.len()
        )));
    }
    if r.nrow() != r.ncol() {
        return Err(Error::Invalid(format!(
            "R is {} by {}; R does not stop on it, and the port needs it square",
            r.nrow(),
            r.ncol()
        )));
    }
    let r = match r {
        ReferenceMatrix::Values(r) => r,
        ReferenceMatrix::NonNumeric(meta) if meta.symmetric => {
            return Err(stop(messages::R_NOT_DOUBLE));
        }
        ReferenceMatrix::NonNumeric(_) => {
            log.push(messages::not_symmetric_warning("R"));
            return Err(unsupported(messages::MATRIX_OF_STRINGS));
        }
    };
    let capacity = working_capacity(r.ncol(), c.null_weight);
    let mut r_eigen = r_eigen;
    let mut r = match is_symmetric(&r) {
        Some(true) => r,
        _ => {
            r_eigen = None;
            log.push(messages::not_symmetric_warning("R"));
            // `(R + t(R)) / 2` fails by accident on strings.
            if r.storage() == Storage::Other {
                return Err(unsupported(messages::MATRIX_OF_STRINGS));
            }
            let (rows, cols, data, dimnames) = r.into_parts();
            Matrix::from_parts(
                rows,
                cols,
                Cow::Owned(symmetrized(data, cols, capacity)),
                dimnames,
            )
        }
    };
    // `is.double(R)`, after the symmetry check. `(R + t(R)) / 2` makes a symmetrized R double,
    // and `from_parts` marks it so. An integer R fails it too; the port reads one as doubles.
    if !r.storage().is_numeric() {
        return Err(stop(messages::R_NOT_DOUBLE));
    }

    if let Some(maf) = &opts.maf {
        if maf.len() != z.len() {
            return Err(stop(format!(
                "The length of maf does not agree with expected {}.",
                z.len()
            )));
        }
        r_eigen = None;
        let id = maf_keep(maf, opts.maf_thresh);
        if id.len() < 2 {
            return Err(maf_keeps_too_few(id.len()));
        }
        check_subscripts(&id, r.ncol())?;
        r = r.subset_square(&id, working_capacity(id.len(), c.null_weight));
        z = z.subset(&id);
        prior_weights = subset_prior_weights(prior_weights.as_ref(), &id)?;
    }

    if z.data.iter().any(|v| v.is_infinite()) {
        return Err(stop("z contains infinite values."));
    }
    if r.data().iter().any(|v| v.is_nan()) {
        return Err(stop("R matrix contains missing values."));
    }
    if z.data.iter().any(|v| v.is_nan()) {
        log.push(messages::na_replaced_warning("z-scores"));
        z = z.map(|v| if v.is_nan() { 0.0 } else { v });
    }

    let nw = normalize_null_weight(c.null_weight, prior_weights, r.ncol())?;
    if nw.add_null() {
        r_eigen = None;
        let (_, cols, data, dimnames) = r.into_parts();
        let mut buf = data.into_owned();
        pad_null_in_place(&mut buf, cols);
        r = Matrix::from_parts(
            cols + 1,
            cols + 1,
            Cow::Owned(buf),
            pad_both_dimnames(dimnames.as_ref()),
        );
        z = z.push_zero();
    }
    let p = r.ncol();
    let prior_weights = normalize_prior_weights::<P>(nw.prior_weights, p)?;

    let eigen = match r_eigen {
        Some(given) if given.is_square_of_size(p) => given.clone(),
        Some(given) if given.values.len() == p => return Err(stop("non-conformable arguments")),
        _ => eigen_symmetric(r.view()).map_err(stop)?,
    };
    // Only check_R compares r_tol in an if(); a NaN r_tol finds no low eigenvalue under
    // check_z, and `values[values < r_tol] <- 0` leaves the values alone.
    if opts.check_r && opts.r_tol.is_nan() {
        return Err(na_condition());
    }
    if opts.check_r && eigen.values.iter().any(|&v| v < -opts.r_tol) {
        // min() of the eigenvalues, which eigen() returns in decreasing order.
        let smallest = eigen.values[p - 1];
        return Err(stop(format!(
            "The correlation matrix ({p} by {p}) is not a positive semidefinite matrix. The \
             smallest eigenvalue is {}. You can bypass this by \"check_R = FALSE\" which instead \
             sets negative eigenvalues to 0 to allow for continued computations.",
            r_double_str(smallest)
        )));
    }
    if opts.check_z {
        // check_projection(eigen_R, z, tol = r_tol, projection_tol = r_tol).
        let proj = low_eigen_projection_fraction::<P>(
            &eigen.values,
            eigen.vectors.as_ref(),
            &z.data,
            opts.r_tol,
            0.0,
        );
        if proj.low_eigen_count > 0 {
            if proj.evaluable && proj.fraction.is_nan() {
                return Err(na_condition());
            }
            if proj.evaluable && proj.fraction > opts.r_tol {
                log.push(Message::warning(
                    "Input z does not lie in the space of non-zero eigenvectors of R.",
                ));
            } else {
                log.push(Message {
                    class: messages::Class::Message,
                    text: "Input z is in space spanned by the non-zero eigenvectors of R.\n\n"
                        .into(),
                });
            }
        }
    }
    Ok(PreparedRoute {
        z,
        null_weight: nw.null_weight,
        prior_weights,
        reference: Reference::R(r),
        eigen,
    })
}

/// `susie_rss_lambda(z, R, n, X = X, lambda = lambda, ...)`: construct the data and params, then
/// run `susie_workhorse`. Exactly one of `r` and `x` is given, as in R.
pub fn susie_rss_lambda<P: OracleProfile>(
    z: Option<Vector<'_>>,
    r: Option<PanelArg<'_>>,
    r_eigen: Option<&Eigen>,
    x: Option<PanelArg<'_>>,
    n: Option<RNum>,
    opts: &RssLambdaOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let built = rss_lambda_constructor::<P>(z, r, r_eigen, x, n, opts, ctx.log)?;
    workhorse::<P, _>(&built.data, &built.params, ctx)
}
