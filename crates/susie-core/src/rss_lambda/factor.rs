//! The factor matrix `X` of `susie_rss_lambda`: `standardize_X`, so that `crossprod(X)` is the
//! correlation matrix of the panel, and `eigen_from_X`, the decomposition of that crossproduct
//! from the singular values of `X`.
//!
//! Derived from: susieR 4134b03 `R/susie_utils.R` (`standardize_X`) and `R/susie_rss_utils.R`
//! (`eigen_from_X`).

use super::{PreparedRoute, Reference, RssLambdaOptions};
use crate::data::ReferenceMatrix;
use crate::data::messages::{self, Error, Message, stop, unsupported};
use crate::data::robj::{Storage, Vector};
use crate::data::ss::{maf_keep, subset_prior_weights};
use crate::data::weights::{normalize_null_weight, normalize_prior_weights};
use crate::rmath::lapack::Eigen;
use crate::rmath::lapack::svd;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::ops::pmax0;
use crate::rmath::profile::OracleProfile;

/// The `X` route of `rss_lambda_constructor`: the check of `ncol(X)`, the `maf` filter, the
/// checks on `z`, the null column, the prior weights, then `standardize_X` and `eigen_from_X`.
/// susieR checks neither the symmetry nor the missing values of `X` here, and skips `check_R`
/// and `check_z`; `svd` stops on a value that is not finite. `standardize_X` is the first
/// step that computes with `X`, so an `X` of strings is refused there.
pub(super) fn x_route<'a, P: OracleProfile>(
    mut z: Vector<'static>,
    x: ReferenceMatrix<'_>,
    mut prior_weights: Option<Vector<'static>>,
    opts: &RssLambdaOptions,
    log: &mut Vec<Message>,
) -> Result<PreparedRoute<'a>, Error> {
    if x.ncol() != z.len() {
        return Err(stop(format!(
            "The number of columns of X ({}) does not agree with expected ({}).",
            x.ncol(),
            z.len()
        )));
    }
    let mut x = match x {
        ReferenceMatrix::Values(x) if x.storage() != Storage::Other => Some(x),
        _ => None,
    };
    if let Some(maf) = &opts.maf {
        if maf.len() != z.len() {
            return Err(stop(format!(
                "The length of maf does not agree with expected {}.",
                z.len()
            )));
        }
        // X[, id, drop = FALSE] keeps a matrix whatever id holds.
        let id = maf_keep(maf, opts.maf_thresh);
        x = x.map(|matrix| matrix.subset_cols(&id));
        z = z.subset(&id);
        prior_weights = subset_prior_weights(prior_weights.as_ref(), &id)?;
    }
    if z.data.iter().any(|v| v.is_infinite()) {
        return Err(stop("z contains infinite values."));
    }
    if z.data.iter().any(|v| v.is_nan()) {
        log.push(messages::na_replaced_warning("z-scores"));
        z = z.map(|v| if v.is_nan() { 0.0 } else { v });
    }
    let nw = normalize_null_weight(opts.common.null_weight, prior_weights, z.len())?;
    let add_null = nw.add_null();
    if add_null {
        z = z.push_zero();
    }
    let p = z.len();
    let prior_weights = normalize_prior_weights::<P>(nw.prior_weights, p)?;
    // standardize_X() fails by accident on strings.
    let Some(mut x) = x else {
        return Err(unsupported(messages::MATRIX_OF_STRINGS));
    };
    if add_null {
        x = x.cbind_zero();
    }
    let x = standardize_x::<P>(x.view());
    let eigen = eigen_from_x(x.as_ref(), p).map_err(stop)?;
    Ok(PreparedRoute {
        z,
        null_weight: nw.null_weight,
        prior_weights,
        reference: Reference::X(x),
        eigen,
    })
}

pub(super) use crate::rmath::ops::standardize_x;

/// `eigen_from_X(X, p)`: the eigenvalues `pmax(d^2, 0)` of `crossprod(X)` and its eigenvectors
/// `v`, from `svd(X, nu = 0)`, padded with zeros to `p` of each and put in decreasing order of
/// the values. The error is `svd`'s message.
pub(super) fn eigen_from_x(x: MatRef<'_>, p: usize) -> Result<Eigen, String> {
    let k = x.nrow().min(x.ncol());
    let s = svd(x, 0, k)?;
    let v = s.v.expect("nv = min(n, p) asks for v");
    let mut values = pmax0(&s.d.iter().map(|d| d * d).collect::<Vec<f64>>());
    // cbind(v, matrix(0, p, p - ncol(v))) and c(values, rep(0, p - length(values))), where v
    // has min(nrow(X), p) columns.
    let mut vectors = v.into_vec();
    vectors.resize(p * p, 0.0);
    values.resize(p, 0.0);
    // order(values, decreasing = TRUE) is R's radix sort, which keeps tied values in their
    // order; a stable sort on the reversed comparison does the same. No value is NaN.
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let sorted_values = idx.iter().map(|&i| values[i]).collect();
    let mut sorted_vectors = Vec::with_capacity(vectors.len());
    for &i in &idx {
        sorted_vectors.extend_from_slice(&vectors[i * p..(i + 1) * p]);
    }
    Ok(Eigen {
        values: sorted_values,
        vectors: Mat::from_vec(p, idx.len(), sorted_vectors).expect("p rows per column"),
    })
}
