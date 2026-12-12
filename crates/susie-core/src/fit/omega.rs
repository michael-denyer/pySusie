//! The panel weights of multi-panel `susie_rss`: the expected log-likelihood of `z` as a function
//! of the weights `omega` on the simplex, its two evaluators, and the Frank-Wolfe search that
//! maximizes it once per IBSS iteration.
//!
//! Derived from: susieR 4134b03 `R/susie_rss_utils.R` (`safe_pd_decomp`, `form_X_meta`,
//! `precompute_omega_cache`, `precompute_omega_iteration`, `eval_omega_eloglik_reduced`,
//! `eigen_from_reduced`, `eval_omega_eloglik_R`, `optimize_omega`, `.omega_tol`) and
//! `R/rss_mismatch.R` (`get_mixture_omega`, `get_current_R_finite_B`).
//!
//! Every function keeps R's order of operations, so each value holds R's bits.

use crate::data::Error;
use crate::data::messages::{na_condition, stop, unsupported};
use crate::rmath::NA_REAL;
use crate::rmath::blas;
use crate::rmath::brent::optimize;
use crate::rmath::lapack;
use crate::rmath::lapack::svd;
use crate::rmath::lapack::{Eigen, eigen_symmetric};
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, crossprod, matprod};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

use super::OPTIMIZE_TOL;
use super::elbo::sum_product;
use crate::rmath::ops::{pmax0, r_max, symmetrize, which_max};

/// `.omega_tol$convergence`: the largest change in omega that ends the weight updates.
const CONVERGENCE: f64 = 1e-3;
/// `.omega_tol$fw_stop`: the smallest gain a Frank-Wolfe step must make.
const FW_STOP: f64 = 1e-6;
/// `.omega_tol$fw_max_iter`.
const FW_MAX_ITER: usize = 5;

fn threads(m: MatRef<'_>) -> usize {
    blas::threads_for(m.nrow() * m.ncol(), blas::max_threads())
}

/// `x %*% y`.
pub(crate) fn mm<P: OracleProfile>(x: Operand<'_>, y: Operand<'_>) -> Mat {
    let t = match &x {
        Operand::Matrix(m) => threads(*m),
        Operand::Scanned(s) => threads(s.view()),
        Operand::Vector(_) => 1,
    };
    matprod::<P>(x, y, t).expect("conformable by construction")
}

/// `crossprod(x, y)`.
pub(crate) fn cp<P: OracleProfile>(x: Operand<'_>, y: Operand<'_>) -> Mat {
    let t = match &x {
        Operand::Matrix(m) => threads(*m),
        Operand::Scanned(s) => threads(s.view()),
        Operand::Vector(_) => 1,
    };
    crossprod::<P>(x, y, t).expect("conformable by construction")
}

/// `omega[1] * M[[1]]`, then `M_omega + omega[k] * M[[k]]` for each later panel, as both
/// evaluators and `eigen_from_reduced` form the weighted sum.
pub(crate) fn weighted_sum(omega: &[f64], panels: &[Mat]) -> Mat {
    let mut sum: Vec<f64> = panels[0].data().iter().map(|v| omega[0] * v).collect();
    for (w, m) in omega.iter().zip(panels).skip(1) {
        for (s, v) in sum.iter_mut().zip(m.data()) {
            *s += w * v;
        }
    }
    Mat::from_vec(panels[0].nrow(), panels[0].ncol(), sum).expect("the panel shape")
}

/// `get_mixture_omega(data, model)`: `omega`, or the initial weights before the first update,
/// with negative weights set to 0 and rescaled to sum to 1. A vector of the wrong length, with a
/// value that is not finite, or with no positive weight gives the uniform weights.
pub(crate) fn mixture_omega<P: OracleProfile>(omega: &[f64], k: usize) -> Vec<f64> {
    let uniform = || vec![1.0 / k as f64; k];
    let mut w = if omega.len() != k || omega.iter().any(|v| !v.is_finite()) {
        uniform()
    } else {
        omega.to_vec()
    };
    for v in &mut w {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    let mut total = reduce::sum::<P>(&w, false);
    if total <= 0.0 {
        w = uniform();
        total = reduce::sum::<P>(&w, false);
    }
    w.iter().map(|v| v / total).collect()
}

/// `1 / sum(omega^2 / B_list)`, the effective reference size of the weighted panels.
pub(crate) fn effective_b<P: OracleProfile>(omega: &[f64], b_list: &[f64]) -> f64 {
    let terms: Vec<f64> = omega.iter().zip(b_list).map(|(w, b)| w * w / b).collect();
    1.0 / reduce::sum::<P>(&terms, false)
}

/// `form_X_meta(X_list, omega)`: the panels stacked, each scaled by `sqrt(omega_k)`, with the
/// rows of a panel of weight 0 left at 0.
pub(crate) fn form_x_meta(x_list: &[Mat], omega: &[f64]) -> Mat {
    let p = x_list[0].ncol();
    // lint-allow(iter-reductions): an integer count of rows.
    let rows: usize = x_list.iter().map(Mat::nrow).sum();
    let mut out = vec![0.0; rows * p];
    let mut offset = 0;
    for (x, &w) in x_list.iter().zip(omega) {
        if w > 0.0 {
            let root = w.sqrt();
            let x = x.as_ref();
            for j in 0..p {
                for i in 0..x.nrow() {
                    out[offset + i + j * rows] = root * x.get(i, j);
                }
            }
        }
        offset += x.nrow();
    }
    Mat::from_vec(rows, p, out).expect("rows by p")
}

/// What `safe_pd_decomp(S, z)` returns: `log|S|` over its positive eigenvalues, `S^{-1} z`, and
/// the solve itself, by Cholesky when `chol(S)` succeeds and by the eigendecomposition otherwise.
enum Decomp {
    Chol(Mat),
    Eigen { q_pos: Mat, d_pos: Vec<f64> },
}

struct SafePd {
    logdet: f64,
    r_eff: usize,
    decomp: Decomp,
}

impl SafePd {
    /// `safe_pd_decomp(S)`.
    fn new<P: OracleProfile>(s: &Mat) -> Result<SafePd, Error> {
        let r = s.nrow();
        if let Ok(l) = lapack::chol(s.as_ref()) {
            let logs: Vec<f64> = (0..r).map(|i| l.as_ref().get(i, i).ln()).collect();
            return Ok(SafePd {
                logdet: 2.0 * reduce::sum::<P>(&logs, false),
                r_eff: r,
                decomp: Decomp::Chol(l),
            });
        }
        let eig = eigen_symmetric(s.as_ref()).map_err(stop)?;
        let d = pmax0(&eig.values);
        let cut = f64::EPSILON * r_max(&d);
        let pos: Vec<usize> = (0..d.len()).filter(|&i| d[i] > cut).collect();
        let d_pos: Vec<f64> = pos.iter().map(|&i| d[i]).collect();
        let q_pos = eig.vectors.columns(&pos);
        let logs: Vec<f64> = d_pos.iter().map(|v| v.ln()).collect();
        Ok(SafePd {
            logdet: reduce::sum::<P>(&logs, false),
            r_eff: pos.len(),
            decomp: Decomp::Eigen { q_pos, d_pos },
        })
    }

    /// `solve_fn(v)` on an r by `ncol` matrix.
    fn solve<P: OracleProfile>(&self, v: &[f64], ncol: usize) -> Result<Vec<f64>, Error> {
        match &self.decomp {
            Decomp::Chol(l) => {
                let r = l.nrow();
                // backsolve(L, backsolve(L, v, transpose = TRUE))
                let inner = lapack::backsolve_cols::<P>(l.as_ref(), v, r, ncol, true, true)
                    .map_err(stop)?;
                lapack::backsolve_cols::<P>(l.as_ref(), &inner, r, ncol, true, false).map_err(stop)
            }
            Decomp::Eigen { q_pos, d_pos } => {
                // Q_pos %*% (crossprod(Q_pos, v) / d_pos)
                let rows = q_pos.nrow();
                let v = MatRef::new(rows, ncol, v).expect("r by ncol");
                let mut qtv = cp::<P>(Operand::Matrix(q_pos.as_ref()), Operand::Matrix(v));
                let k = d_pos.len();
                for (i, x) in qtv.data_mut().iter_mut().enumerate() {
                    *x /= d_pos[i % k.max(1)];
                }
                Ok(mm::<P>(
                    Operand::Matrix(q_pos.as_ref()),
                    Operand::Matrix(qtv.as_ref()),
                )
                .into_vec())
            }
        }
    }
}

/// `data$omega_cache`: the panels projected onto the joint row space of the stacked factor
/// matrices, for a short `X` list.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OmegaCache {
    /// p by r.
    v_s: Mat,
    /// `crossprod(X_k %*% V_s)`, r by r.
    a_list: Vec<Mat>,
    /// `crossprod(V_s, z)`.
    vsz: Vec<f64>,
    /// `sum(z^2)`.
    z_norm2: f64,
}

impl OmegaCache {
    /// `precompute_omega_cache(X_list, z)`.
    pub(crate) fn new<P: OracleProfile>(x_list: &[Mat], z: &[f64]) -> Result<OmegaCache, Error> {
        let p = x_list[0].ncol();
        // lint-allow(iter-reductions): an integer count of rows.
        let rows: usize = x_list.iter().map(Mat::nrow).sum();
        let mut stack = vec![0.0; rows * p];
        let mut offset = 0;
        for x in x_list {
            let x = x.as_ref();
            for j in 0..p {
                stack[offset + j * rows..offset + j * rows + x.nrow()].copy_from_slice(x.col(j));
            }
            offset += x.nrow();
        }
        let stack = MatRef::new(rows, p, &stack).expect("rows by p");
        let sv = svd(stack, 0, rows.min(p)).map_err(stop)?;
        let v = sv.v.expect("nv > 0");
        let keep: Vec<usize> = (0..sv.d.len()).filter(|&i| sv.d[i] > 1e-8).collect();
        let v_s = v.columns(&keep);
        let a_list = x_list
            .iter()
            .map(|x| {
                let zk = mm::<P>(Operand::Matrix(x.as_ref()), Operand::Matrix(v_s.as_ref()));
                cp::<P>(Operand::Matrix(zk.as_ref()), Operand::Matrix(zk.as_ref()))
            })
            .collect();
        let vsz = cp::<P>(Operand::Matrix(v_s.as_ref()), Operand::Vector(z)).into_vec();
        let squares: Vec<f64> = z.iter().map(|v| v * v).collect();
        Ok(OmegaCache {
            v_s,
            a_list,
            vsz,
            z_norm2: reduce::sum::<P>(&squares, false),
        })
    }

    fn r(&self) -> usize {
        self.v_s.ncol()
    }

    /// `eigen_from_reduced(cache, omega, K, p)` with `pmax(values, 0)` applied once more, as
    /// `get_R_mismatch_eigen` returns it.
    pub(crate) fn eigen<P: OracleProfile>(&self, omega: &[f64], p: usize) -> Result<Eigen, Error> {
        let a = weighted_sum(omega, &self.a_list);
        let eig = eigen_symmetric(symmetrize(a.as_ref()).as_ref()).map_err(stop)?;
        let mut d = pmax0(&eig.values);
        let full = mm::<P>(
            Operand::Matrix(self.v_s.as_ref()),
            Operand::Matrix(eig.vectors.as_ref()),
        );
        let r = self.r();
        let mut vectors = full.into_vec();
        if r < p {
            vectors.resize(p * p, 0.0);
            d.resize(p, 0.0);
        }
        Ok(Eigen {
            values: pmax0(&d),
            vectors: Mat::from_vec(p, p.max(r), vectors).expect("p by p"),
        })
    }
}

/// The posterior summaries the omega objective reads, on the z-score scale, as
/// `update_fitted_values.ss_mixture` leaves them after the last effect update.
#[derive(Clone, Debug)]
pub(crate) struct Moments {
    /// `sw * alpha * mu * sqrt(n - 1)`, L by p.
    pub z: Mat,
    /// `colSums(Z)`.
    pub zbar: Vec<f64>,
    /// `colSums(sw * alpha * mu2 * (n - 1))`.
    pub diag_postb2: Vec<f64>,
}

/// `eval_omega_eloglik_R`: the objective at `omega`, from the eigendecomposition of the p by p
/// mixture of the panel correlation matrices.
pub(crate) fn eloglik_full<P: OracleProfile>(
    panel_r: &[Mat],
    omega: &[f64],
    z: &[f64],
    m: &Moments,
    sigma2: f64,
    lambda: f64,
) -> Result<f64, Error> {
    let r_omega = symmetrize(weighted_sum(omega, panel_r).as_ref());
    let eig = eigen_symmetric(r_omega.as_ref()).map_err(stop)?;
    let d = pmax0(&eig.values);
    let v = eig.vectors.as_ref();
    let p = d.len();

    let vtz = cp::<P>(Operand::Matrix(v), Operand::Vector(z)).into_vec();
    let sq = |x: &[f64]| x.iter().map(|v| v * v).collect::<Vec<f64>>();
    let z_null_norm2 = r_max(&[
        reduce::sum::<P>(&sq(z), false) - reduce::sum::<P>(&sq(&vtz), false),
        0.0,
    ]);
    let s_diag: Vec<f64> = d.iter().map(|x| sigma2 * x + lambda).collect();
    // ifelse(S_diag > 0, 1 / S_diag, 0), NA where the test is.
    let dinv: Vec<f64> = s_diag
        .iter()
        .map(|&s| {
            if s.is_nan() {
                NA_REAL
            } else if s > 0.0 {
                1.0 / s
            } else {
                0.0
            }
        })
        .collect();
    let dinv_d2: Vec<f64> = (0..p).map(|i| dinv[i] * (d[i] * d[i])).collect();
    // S_diag[S_diag > 0] keeps an NA for each NA test.
    let s_pos: Vec<f64> = s_diag
        .iter()
        .filter(|s| s.is_nan() || **s > 0.0)
        .map(|&s| if s.is_nan() { NA_REAL } else { s })
        .collect();
    let logs: Vec<f64> = s_pos.iter().map(|s| s.ln()).collect();
    let logdet_term = -0.5 * reduce::sum::<P>(&logs, false);
    let mut z_sinv_z = {
        let terms: Vec<f64> = (0..p).map(|i| dinv[i] * (vtz[i] * vtz[i])).collect();
        reduce::sum::<P>(&terms, false)
    };
    if lambda > 0.0 {
        z_sinv_z += z_null_norm2 / lambda;
    }

    let scaled: Vec<f64> = (0..p).map(|i| dinv[i] * d[i] * vtz[i]).collect();
    let rsinvz = mm::<P>(Operand::Matrix(v), Operand::Vector(&scaled)).into_vec();
    let term2 = -2.0 * sum_product::<P>(&m.zbar, &rsinvz);

    let vtzbar = cp::<P>(Operand::Matrix(v), Operand::Vector(&m.zbar)).into_vec();
    let term3 = {
        let terms: Vec<f64> = (0..p)
            .map(|i| (vtzbar[i] * vtzbar[i]) * dinv_d2[i])
            .collect();
        reduce::sum::<P>(&terms, false)
    };

    let zv = mm::<P>(Operand::Matrix(m.z.as_ref()), Operand::Matrix(v));
    let zv2 = Mat::from_vec(zv.nrow(), zv.ncol(), sq(zv.data())).expect("the shape of ZV");
    let term4 = -reduce::sum::<P>(
        mm::<P>(Operand::Matrix(zv2.as_ref()), Operand::Vector(&dinv_d2)).data(),
        false,
    );

    // colSums(t(V)^2 * DinvD2): entry (i, j) of t(V)^2 is V[j, i]^2, scaled by DinvD2[i].
    let tv = eig.vectors.transpose();
    let weighted: Vec<f64> = tv
        .data()
        .iter()
        .enumerate()
        .map(|(k, x)| (x * x) * dinv_d2[k % p])
        .collect();
    let diag_rsinvr = reduce::col_sums::<P>(MatRef::new(p, p, &weighted).expect("p by p"), false);
    let term5 = sum_product::<P>(&diag_rsinvr, &m.diag_postb2);

    let er2 = z_sinv_z + term2 + term3 + term4 + term5;
    let p_eff = s_pos.len() as f64;
    Ok(-p_eff / 2.0 * (2.0 * std::f64::consts::PI).ln() + logdet_term - 0.5 * er2)
}

/// `precompute_omega_iteration(cache, zbar, diag_postb2, Z)`.
pub(crate) struct IterCache {
    vsz_bar: Vec<f64>,
    /// `Z %*% V_s`, L by r.
    zvs: Mat,
    m_postb2: Mat,
}

impl IterCache {
    pub(crate) fn new<P: OracleProfile>(cache: &OmegaCache, m: &Moments) -> IterCache {
        let vs = cache.v_s.as_ref();
        let vsz_bar = cp::<P>(Operand::Matrix(vs), Operand::Vector(&m.zbar)).into_vec();
        let zvs = mm::<P>(Operand::Matrix(m.z.as_ref()), Operand::Matrix(vs));
        let p = vs.nrow();
        // V_s * diag_postb2 scales row i by diag_postb2[i].
        let scaled: Vec<f64> = vs
            .data()
            .iter()
            .enumerate()
            .map(|(k, x)| x * m.diag_postb2[k % p])
            .collect();
        let scaled = MatRef::new(p, vs.ncol(), &scaled).expect("p by r");
        let m_postb2 = cp::<P>(Operand::Matrix(scaled), Operand::Matrix(vs));
        IterCache {
            vsz_bar,
            zvs,
            m_postb2,
        }
    }
}

/// `eval_omega_eloglik_reduced`: the objective at `omega` in the joint reduced basis, by the
/// Cholesky factor of the r by r `sigma2 * A(omega) + lambda * I`, or by its eigendecomposition
/// where that factor fails.
pub(crate) fn eloglik_reduced<P: OracleProfile>(
    cache: &OmegaCache,
    omega: &[f64],
    it: &IterCache,
    sigma2: f64,
    lambda: f64,
    p: usize,
) -> Result<f64, Error> {
    let r = cache.r();
    let a_omega = weighted_sum(omega, &cache.a_list);
    let s_r: Vec<f64> = a_omega
        .data()
        .iter()
        .enumerate()
        .map(|(k, a)| sigma2 * a + lambda * if k % r == k / r { 1.0 } else { 0.0 })
        .collect();
    let decomp = SafePd::new::<P>(&Mat::from_vec(r, r, s_r).expect("r by r"))?;
    let sinv_vsz = decomp.solve::<P>(&cache.vsz, 1)?;

    let logdet_null = if lambda > 0.0 {
        (p as f64 - r as f64) * lambda.ln()
    } else {
        0.0
    };
    let logdet_term = -0.5 * (decomp.logdet + logdet_null);
    let vsz2: Vec<f64> = cache.vsz.iter().map(|v| v * v).collect();
    let z_null_norm2 = r_max(&[cache.z_norm2 - reduce::sum::<P>(&vsz2, false), 0.0]);
    let mut z_sinv_z = sum_product::<P>(&cache.vsz, &sinv_vsz);
    if lambda > 0.0 {
        z_sinv_z += z_null_norm2 / lambda;
    }
    let p_eff = if lambda > 0.0 { p } else { decomp.r_eff } as f64;

    let a = a_omega.as_ref();
    let rsinvz_r = mm::<P>(Operand::Matrix(a), Operand::Vector(&sinv_vsz)).into_vec();
    let term2 = -2.0 * sum_product::<P>(&it.vsz_bar, &rsinvz_r);

    let a_vsz_bar = mm::<P>(Operand::Matrix(a), Operand::Vector(&it.vsz_bar)).into_vec();
    let sinv_a_vsz_bar = decomp.solve::<P>(&a_vsz_bar, 1)?;
    let term3 = sum_product::<P>(&a_vsz_bar, &sinv_a_vsz_bar);

    let zvs_t = it.zvs.transpose();
    let a_zvs_t = mm::<P>(Operand::Matrix(a), Operand::Matrix(zvs_t.as_ref()));
    let l = a_zvs_t.ncol();
    let sinv_a_zvs_t = decomp.solve::<P>(a_zvs_t.data(), l)?;
    let term4 = -sum_product::<P>(a_zvs_t.data(), &sinv_a_zvs_t);

    let am = mm::<P>(Operand::Matrix(a), Operand::Matrix(it.m_postb2.as_ref()));
    let ama = mm::<P>(Operand::Matrix(am.as_ref()), Operand::Matrix(a));
    let sinv_ama = decomp.solve::<P>(ama.data(), r)?;
    let diag: Vec<f64> = (0..r).map(|i| sinv_ama[i + i * r]).collect();
    let term5 = reduce::sum::<P>(&diag, false);

    let er2 = z_sinv_z + term2 + term3 + term4 + term5;
    Ok(-p_eff / 2.0 * (2.0 * std::f64::consts::PI).ln() + logdet_term - 0.5 * er2)
}

/// An objective of NaN at every grid point or vertex, where susieR goes on with an empty `omega`
/// and fails by accident.
fn all_nan() -> Error {
    unsupported("a list of panels whose omega objective is NaN at every grid point or vertex")
}

/// What `optimize_omega` returns.
pub(crate) struct OmegaStep {
    pub omega: Vec<f64>,
    pub converged: bool,
}

/// `optimize_omega(eval_fn, omega_cur, K)`: for two panels a grid of step 0.25 on the simplex
/// first, then at most five Frank-Wolfe steps, each a line search by `optimize` toward the best
/// vertex. R stops where a gain is NA.
pub(crate) fn optimize_omega<P: OracleProfile>(
    mut objective: impl FnMut(&[f64]) -> Result<f64, Error>,
    omega_cur: &[f64],
) -> Result<OmegaStep, Error> {
    let k = omega_cur.len();
    let mut omega = omega_cur.to_vec();
    let mut cur_val = objective(&omega)?;
    let mut vertex_cache = None;
    if k == 2 {
        // seq(0, 1, 0.25)
        let grid: Vec<f64> = (0..5).map(|i| f64::from(i) * 0.25).collect();
        let vals = grid
            .iter()
            .map(|&w| objective(&[w, 1.0 - w]))
            .collect::<Result<Vec<f64>, Error>>()?;
        let best = which_max(&vals).ok_or_else(all_nan)?;
        omega = vec![grid[best], 1.0 - grid[best]];
        cur_val = r_max(&vals);
        vertex_cache = Some(vec![vals[0], vals[4]]);
    }
    let mut failed: Option<Error> = None;
    for _ in 0..FW_MAX_ITER {
        let vertex_vals = match vertex_cache.take() {
            Some(v) => v,
            None => (0..k)
                .map(|j| {
                    let mut e = vec![0.0; k];
                    e[j] = 1.0;
                    objective(&e)
                })
                .collect::<Result<Vec<f64>, Error>>()?,
        };
        let star = which_max(&vertex_vals).ok_or_else(all_nan)?;
        let mut s = vec![0.0; k];
        s[star] = 1.0;
        let base = omega.clone();
        let line = |gamma: f64| -> f64 {
            let w: Vec<f64> = (0..k)
                .map(|j| (1.0 - gamma) * base[j] + gamma * s[j])
                .collect();
            match objective(&w) {
                Ok(v) => v,
                Err(e) => {
                    failed.get_or_insert(e);
                    f64::NAN
                }
            }
        };
        let opt = optimize::<P>(line, 0.0, 1.0, OPTIMIZE_TOL, true)
            .expect("the interval and tolerance are valid");
        if let Some(e) = failed.take() {
            return Err(e);
        }
        let gain = opt.objective - cur_val;
        if gain.is_nan() {
            return Err(na_condition());
        }
        if gain < FW_STOP {
            break;
        }
        omega = (0..k)
            .map(|j| (1.0 - opt.argmin) * omega[j] + opt.argmin * s[j])
            .collect();
        cur_val = opt.objective;
    }
    let change: Vec<f64> = omega
        .iter()
        .zip(omega_cur)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let largest = r_max(&change);
    if largest.is_nan() {
        return Err(na_condition());
    }
    Ok(OmegaStep {
        omega,
        converged: largest < CONVERGENCE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omega_which_max_skips_nan_and_keeps_the_first() {
        assert_eq!(which_max(&[f64::NAN, 2.0, 3.0, 3.0]), Some(2));
        assert_eq!(which_max(&[f64::NAN, f64::NAN]), None);
    }

    #[test]
    fn omega_pmax0_keeps_nan_and_negative_zero() {
        let out = pmax0(&[-1.0, -0.0, f64::NAN, 2.0]);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1].to_bits(), (-0.0f64).to_bits());
        assert!(out[2].is_nan());
        assert_eq!(out[3], 2.0);
    }

    #[test]
    fn omega_form_x_meta_zeroes_a_panel_without_weight() {
        let a = Mat::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Mat::from_vec(1, 2, vec![5.0, 6.0]).unwrap();
        let m = form_x_meta(&[a, b], &[0.25, 0.0]);
        assert_eq!(m.data(), &[0.5, 1.0, 0.0, 1.5, 2.0, 0.0]);
    }
}
