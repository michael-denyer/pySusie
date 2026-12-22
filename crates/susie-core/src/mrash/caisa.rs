//! `caisa_cpp`, the coordinate ascent of `mr.ash`.
//!
//! Derived from: susieR 2.0.0 `src/caisa.cpp` (`caisa_cpp`) and `src/mr_ash.h` (`updatebetaj`,
//! `outerAddition`).
//!
//! Three logarithms of the C++ inner loop do not depend on the coordinate's state: the log of
//! the old mixture weights changes once a sweep, and the logs of `1 + sa2 * w` and of `S2inv`
//! never change. They are taken once here instead of once per coordinate and sweep. The values
//! and the order of every sum are the C++ code's, so the bits are too. The two residual
//! updates of a coordinate run as one pass, each element still taking both updates in order.

use crate::rmath::arma::{converged, dot, pairwise, softmax_in_place};
use crate::rmath::mat::MatRef;
use crate::rmath::profile::OracleProfile;

/// `method_q`: how the residual variance is updated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigmaUpdate {
    /// `"sigma_dep_q"`.
    DependentQ,
    /// `"sigma_indep_q"`.
    IndependentQ,
}

/// The coordinate each step updates.
#[derive(Clone, Copy, Debug)]
pub enum Order<'a> {
    /// `0..p` in turn, every sweep: R's `rep(0:(p-1), max.iter)`.
    Cyclic,
    /// The 0-based coordinates one after another across sweeps, as `caisa_cpp` reads its `o`.
    Listed(&'a [usize]),
    /// `period` read `times` times over: R's `rep(update.order - 1, max.iter)`.
    Repeated { period: &'a [usize], times: usize },
}

pub struct CaisaInput<'a> {
    pub x: MatRef<'a>,
    /// `colSums(X^2)`.
    pub w: &'a [f64],
    pub sa2: &'a [f64],
    pub pi: &'a [f64],
    pub beta: &'a [f64],
    pub r: &'a [f64],
    pub sigma2: f64,
    pub order: Order<'a>,
    pub max_iter: usize,
    pub min_iter: i64,
    pub convtol: f64,
    pub epstol: f64,
    pub method_q: SigmaUpdate,
    pub update_pi: bool,
    pub update_sigma: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CaisaOutput {
    pub beta: Vec<f64>,
    pub sigma2: f64,
    pub pi: Vec<f64>,
    pub iter: usize,
    pub varobj: Vec<f64>,
}

/// Where Armadillo's bounds checks stop `caisa_cpp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaisaError {
    /// The vectors do not match the design or do not describe a nonempty mixture.
    InvalidDimensions,
    /// The update order ran out before the sweeps did.
    OrderTooShort,
    /// The update order names a coordinate that `X` does not have.
    OrderOutOfRange,
    /// No sweep ran, so there is no objective to return.
    NoSweep,
}

pub fn caisa<P: OracleProfile>(input: &CaisaInput<'_>) -> Result<CaisaOutput, CaisaError> {
    let CaisaInput {
        x,
        w,
        sa2,
        order,
        max_iter,
        min_iter,
        convtol,
        epstol,
        method_q,
        update_pi,
        update_sigma,
        ..
    } = *input;
    let n = x.nrow();
    let p = x.ncol();
    let k = sa2.len();
    let mut sigma2 = input.sigma2;
    let mut pi = input.pi.to_vec();
    let mut beta = input.beta.to_vec();
    let mut r = input.r.to_vec();
    if max_iter == 0 {
        return Err(CaisaError::NoSweep);
    }
    if k == 0 || pi.len() != k || w.len() != p || beta.len() != p || r.len() != n {
        return Err(CaisaError::InvalidDimensions);
    }

    // `S2inv = 1 / outerAddition(1 / sa2, w)` with its first row set to `epstol`, column `j` at
    // `j * k`, and beside it the two logarithms that depend on `(k, j)` alone.
    let mut s2inv = vec![0.0; k * p];
    let mut half_log1p = vec![0.0; k * p];
    let mut log_s2inv = vec![0.0; k * p];
    for (j, &wj) in w.iter().enumerate().take(p) {
        for (c, &a) in sa2.iter().enumerate() {
            let at = j * k + c;
            s2inv[at] = if c == 0 {
                epstol
            } else {
                1.0 / ((0.0 + wj) + 1.0 / a)
            };
            half_log1p[at] = (a * wj + 1.0).ln() / 2.0;
            log_s2inv[at] = s2inv[at].ln();
        }
    }

    let mut varobj = vec![0.0; max_iter];
    let mut piold = vec![0.0; k];
    let mut betaold = vec![0.0; p];
    let mut log_piold = vec![0.0; k];
    let mut muj = vec![0.0; k];
    let mut phij = vec![0.0; k];
    let pf = p as f64;
    let nf = n as f64;
    let mut step = 0usize;
    let mut iter = 0usize;

    while iter < max_iter {
        let mut a1 = 0.0;
        let mut a2 = 0.0;
        piold.copy_from_slice(&pi);
        betaold.copy_from_slice(&beta);
        pi.fill(0.0);
        for (l, &v) in log_piold.iter_mut().zip(&piold) {
            *l = (v + epstol).ln();
        }

        for _ in 0..p {
            let j = match order {
                Order::Cyclic => step % p,
                Order::Listed(o) => *o.get(step).ok_or(CaisaError::OrderTooShort)?,
                Order::Repeated { period, times } => {
                    if step >= period.len() * times {
                        return Err(CaisaError::OrderTooShort);
                    }
                    period[step % period.len()]
                }
            };
            if j >= p {
                return Err(CaisaError::OrderOutOfRange);
            }
            step += 1;
            let xj = x.col(j);
            let wj = w[j];
            let betaj = beta[j];
            let s2 = &s2inv[j * k..(j + 1) * k];
            let hl = &half_log1p[j * k..(j + 1) * k];

            let bjwj = dot::<P>(&r, xj) + betaj * wj;

            for (m, &s) in muj.iter_mut().zip(s2) {
                *m = bjwj * s;
            }
            muj[0] = 0.0;

            let scale = bjwj / 2.0 / sigma2;
            for c in 0..k {
                phij[c] = log_piold[c] - hl[c] + muj[c] * scale;
            }
            softmax_in_place(&mut phij);

            for (q, &v) in pi.iter_mut().zip(&phij) {
                *q += v / pf;
            }

            let new_betaj = dot::<P>(&phij, &muj);
            beta[j] = new_betaj;

            // `r += xj * betaj`, then `r += -xj * new_betaj`.
            for (ri, &xi) in r.iter_mut().zip(xj) {
                *ri = (*ri + xi * betaj) + (-xi) * new_betaj;
            }

            a1 += bjwj * new_betaj;
            a2 += pairwise(k, |c| phij[c] * (phij[c] + epstol).ln());
            phij[0] = 0.0;
            let ls = &log_s2inv[j * k..(j + 1) * k];
            a2 += -pairwise(k, |c| phij[c] * ls[c]) / 2.0;
        }

        let mut obj = dot::<P>(&r, &r) - pairwise(p, |i| (beta[i] * beta[i]) * w[i]) + a1;

        if update_sigma {
            sigma2 = match method_q {
                SigmaUpdate::IndependentQ => {
                    (obj + pf * (1.0 - pi[0]) * sigma2) / (nf + pf * (1.0 - pi[0]))
                }
                SigmaUpdate::DependentQ => obj / nf,
            };
        }

        if update_pi {
            piold.copy_from_slice(&pi);
        }

        obj = obj / sigma2 / 2.0 + (2.0 * std::f64::consts::PI * sigma2).ln() / 2.0 * nf
            - pairwise(k, |c| pi[c] * (piold[c] + epstol).ln()) * pf
            + a2;
        for c in 1..k {
            obj += pi[c] * sa2[c].ln() * pf / 2.0;
        }
        varobj[iter] = obj;

        if !update_pi {
            pi.copy_from_slice(&piold);
        }

        if iter as i64 >= min_iter - 1 {
            if converged::<P>(&betaold, &beta, convtol) {
                iter += 1;
                break;
            }
            if iter > 0 && varobj[iter] > varobj[iter - 1] {
                break;
            }
        }
        iter += 1;
    }

    if iter == 0 {
        return Err(CaisaError::NoSweep);
    }
    varobj.truncate(iter);
    Ok(CaisaOutput {
        beta,
        sigma2,
        pi,
        iter,
        varobj,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_mixture_fails_before_independent_variance_update() {
        let input = CaisaInput {
            x: MatRef::new(1, 1, &[1.0]).unwrap(),
            w: &[1.0],
            sa2: &[],
            pi: &[],
            beta: &[0.0],
            r: &[1.0],
            sigma2: 1.0,
            order: Order::Cyclic,
            max_iter: 1,
            min_iter: 1,
            convtol: 0.0,
            epstol: 1e-12,
            method_q: SigmaUpdate::IndependentQ,
            update_pi: true,
            update_sigma: true,
        };
        assert_eq!(
            caisa::<crate::rmath::profile::Binary64>(&input),
            Err(CaisaError::InvalidDimensions)
        );
    }
}
