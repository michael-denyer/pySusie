//! Post-fit helpers for `mr.ash`: `coef`, `predict`, and `get.full.posterior`.
//!
//! Derived from: susieR 2.0.0 `R/mr.ash.R` (`coef.mr.ash`, `predict.mr.ash`,
//! `get.full.posterior`).

use super::fit::MrAshFit;
use super::{non_conformable, threads};
use crate::data::messages::{Error, Message};
use crate::rmath::arma::direct_max_iter;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, matprod};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `coef(fit)`: the intercept, then the coefficients.
pub fn coef(fit: &MrAshFit) -> Vec<f64> {
    let mut out = Vec::with_capacity(fit.beta.len() + 1);
    out.push(fit.intercept);
    out.extend_from_slice(&fit.beta);
    out
}

/// `predict(fit, newx)` from the fit's `intercept` and `beta`: `intercept + newx %*% beta`.
/// Without `newx` susieR returns `fit$fitted`, which no fit has, so the result is `None` for
/// R's `NULL`. A vector `newx` follows R's dimension rules for `%*%`.
pub fn predict<P: OracleProfile>(
    intercept: f64,
    beta: &[f64],
    newx: Option<Operand<'_>>,
) -> Result<Option<Vec<f64>>, Error> {
    let Some(newx) = newx else {
        return Ok(None);
    };
    let work = match &newx {
        Operand::Vector(v) => v.len(),
        Operand::Matrix(m) => m.nrow() * m.ncol(),
        Operand::Scanned(s) => s.view().nrow() * s.view().ncol(),
    };
    let product =
        matprod::<P>(newx, Operand::Vector(beta), threads(work)).map_err(non_conformable)?;
    Ok(Some(
        product.data().iter().map(|&v| intercept + v).collect(),
    ))
}

/// `get.full.posterior(fit)`: three `p` by `K` matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct FullPosterior {
    pub phi: Mat,
    pub m: Mat,
    pub s2: Mat,
}

/// The fields of a fit that `get.full.posterior` reads.
#[derive(Clone, Copy, Debug)]
pub struct PosteriorParts<'a> {
    /// `fit$data$X`, the processed `X`.
    pub x: MatRef<'a>,
    /// `fit$data$y`.
    pub y: &'a [f64],
    pub w: &'a [f64],
    pub sa2: &'a [f64],
    pub beta: &'a [f64],
    pub sigma2: f64,
    pub pi: &'a [f64],
}

impl MrAshFit {
    pub fn posterior_parts(&self) -> PosteriorParts<'_> {
        PosteriorParts {
            x: self.data.x.as_ref(),
            y: &self.data.y,
            w: &self.data.w,
            sa2: &self.data.sa2,
            beta: &self.beta,
            sigma2: self.sigma2,
            pi: &self.pi,
        }
    }
}

/// `get.full.posterior(fit)`. It reads `fit$beta` against the processed `X`, as susieR does,
/// also after `standardize` put `beta` back on the scale of the caller's `X`.
pub fn get_full_posterior<P: OracleProfile>(
    parts: &PosteriorParts<'_>,
) -> Result<FullPosterior, Error> {
    get_full_posterior_with_messages::<P>(parts, &mut Vec::new())
}

/// As [`get_full_posterior`], also recording the warnings of R's row maxima.
pub fn get_full_posterior_with_messages<P: OracleProfile>(
    parts: &PosteriorParts<'_>,
    log: &mut Vec<Message>,
) -> Result<FullPosterior, Error> {
    let PosteriorParts {
        x,
        y,
        w,
        sa2,
        beta,
        sigma2,
        pi,
    } = *parts;
    let (n, p) = (x.nrow(), x.ncol());
    let k = sa2.len();
    if y.len() != n || w.len() != p || beta.len() != p || pi.len() != k {
        return Err(Error::Invalid(
            "the fit's X, y, w, beta, sa2 and pi do not fit together".to_string(),
        ));
    }
    if p == 0 || k == 0 {
        if k == 0 {
            // apply calls max once even for a 0 by 0 matrix to determine the result type.
            for _ in 0..p.max(1) {
                log.push(Message::r_warning(
                    "no non-missing arguments to max; returning -Inf",
                ));
            }
        }
        return Ok(FullPosterior {
            phi: Mat::zeros(p, k),
            m: Mat::zeros(p, k),
            s2: Mat::zeros(p, k),
        });
    }

    let fitted = matprod::<P>(Operand::Matrix(x), Operand::Vector(beta), threads(n * p))
        .map_err(non_conformable)?;
    let r: Vec<f64> = y.iter().zip(fitted.data()).map(|(&v, &f)| v - f).collect();
    let xt = x.transpose();
    let r_column = MatRef::new(n, 1, &r).expect("n by 1");
    let xtr = matprod::<P>(
        Operand::Matrix(xt.as_ref()),
        Operand::Matrix(r_column),
        threads(n * p),
    )
    .map_err(non_conformable)?;
    let bw: Vec<f64> = (0..p).map(|j| xtr.data()[j] + w[j] * beta[j]).collect();

    // Column-major p by K: element (j, c) at `c * p + j`.
    let mut s2 = vec![0.0; p * k];
    let mut m = vec![0.0; p * k];
    let mut phi = vec![0.0; p * k];
    for (c, &a) in sa2.iter().enumerate() {
        for j in 0..p {
            let at = c * p + j;
            let s = sigma2 / (w[j] + 1.0 / a);
            s2[at] = s;
            let mean = bw[j] * s / sigma2;
            m[at] = mean;
            phi[at] = -(1.0 + w[j] * a).ln() / 2.0 + mean * (bw[j] / 2.0 / sigma2);
        }
    }
    // `phi = c(pi) * t(exp(phi - apply(phi, 1, max)))`, K by p, then `t(phi) / colSums(phi)`.
    let mut weighted = vec![0.0; k * p];
    for (j, column) in weighted.chunks_exact_mut(k).enumerate() {
        let top = direct_max_iter((0..k).map(|c| phi[c * p + j]));
        for (c, out) in column.iter_mut().enumerate() {
            *out = pi[c] * (phi[c * p + j] - top).exp();
        }
    }
    let weighted = Mat::from_vec(k, p, weighted).expect("K by p");
    let totals = reduce::col_sums::<P>(weighted.as_ref(), false);
    for (c, column) in phi.chunks_exact_mut(p).enumerate() {
        for (j, out) in column.iter_mut().enumerate() {
            *out = weighted.data()[j * k + c] / totals[j];
        }
    }
    let matrix = |data| Mat::from_vec(p, k, data).expect("p by K");
    Ok(FullPosterior {
        phi: matrix(phi),
        m: matrix(m),
        s2: matrix(s2),
    })
}
