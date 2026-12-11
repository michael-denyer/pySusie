//! irlba 2.3.7's `irlba()` as mixsqp 0.3-54's `tsvd` calls it: `irlba(X, nv, tol = 1, svtol)` on
//! a dense double matrix, with no centring, scaling or shift, no start vector, and the defaults
//! `work = nv + 7`, `maxit = 1000`, `reorth = TRUE` and `fastpath = TRUE`. That takes the C
//! implementation, whose random start vector and invariant-subspace restarts come from R's
//! `rnorm`, so the result depends on the random-number state it is given.
//!
//! `tsvd` wraps each call in `tryCatch(..., error = , warning = )`, so the first condition R
//! signals ends the call. [`irlba`] stops at that condition as well and leaves `rng` where R's
//! random-number state is when it is signalled: before any draw for the argument checks, after
//! the whole computation for the two warnings the C path's result raises.
//!
//! The BLAS calls are the reference BLAS 3.12.0 loops of the oracle's `libblas3` and the
//! projected SVD is the vendored reference LAPACK 3.12.0 `dgesdd`, so on x86_64 Linux the result
//! is R's bit for bit (`oracle/m2b/irlba_capture.R`). The macOS arm64 oracle has irlba 2.4.1,
//! a different implementation, which this module does not reproduce.
//!
//! Derived from: irlba 2.3.7 `R/irlba.R` (`irlba`), `src/irlb.c` (`IRLB`, `irlb`) and
//! `src/utility.c` (`orthog`, `convtests`).

use std::fmt;

use crate::rmath::blas::{dgemm_nn, dgemm_nt, dgemv_n, dgemv_t};
use crate::rmath::lapack;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::profile::{FusedSite, OracleProfile};
use crate::rmath::random::rnorm;
use crate::rmath::refblas::{daxpy, dnrm2, dscal};
use crate::rmath::rng::MersenneTwister;

/// `.Machine$double.eps`.
const EPS: f64 = f64::EPSILON;
/// `eps ^ (4 / 5)`, the C path's invariant-subspace tolerance: the bits the oracle's R computes
/// (`oracle/m2b/irlba_capture.R --synthetic`, `eps2.f64`).
const EPS2: f64 = f64::from_bits(0x3d55_1cb4_53b9_5363);
/// `maxit`'s default.
const MAXIT: usize = 1000;

/// `irlba()`'s value: `nv` singular values, `u` (`m` by `nv`), `v` (`n` by `nv`), and the number
/// of restarts and matrix-vector products.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    pub d: Vec<f64>,
    pub u: Mat,
    pub v: Mat,
    pub iter: i32,
    pub mprod: i32,
}

/// The first condition `irlba()` signals, which ends the call under `tsvd`'s `tryCatch`, or a
/// branch R takes that this port does not reproduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// `stop("max(nu, nv) must be positive")`.
    NvNotPositive,
    /// `stop("max(nu, nv) must be strictly less than min(nrow(A), ncol(A))")`.
    NvTooLarge,
    /// The warning for `nv >= 0.5 * min(m, n)`, signalled before any draw.
    LargeFraction,
    /// The C path's return code -4, which R reports as a warning before retrying in R.
    NullSpaceStart,
    /// The warning for `tol * d[1] < eps`.
    BelowMachineEpsilon,
    /// The warning for return code -2: `maxit` restarts without convergence.
    NotConverged,
    /// A branch this port does not take: a non-finite matrix, or the C path's return code -1,
    /// on which R silently reruns the problem in its reference R implementation.
    Unported(&'static str),
}

impl Stop {
    /// Whether R signals this as a warning rather than an error.
    pub fn is_warning(self) -> bool {
        matches!(
            self,
            Stop::LargeFraction
                | Stop::NullSpaceStart
                | Stop::BelowMachineEpsilon
                | Stop::NotConverged
        )
    }
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Stop::NvNotPositive => "max(nu, nv) must be positive",
            Stop::NvTooLarge => "max(nu, nv) must be strictly less than min(nrow(A), ncol(A))",
            Stop::LargeFraction => {
                "You're computing too large a percentage of total singular values, use a standard \
                 svd instead."
            }
            Stop::NullSpaceStart => {
                "fast code path error starting vector near the null space; re-trying with \
                 fastpath=FALSE."
            }
            Stop::BelowMachineEpsilon => "convergence criterion below machine epsilon",
            Stop::NotConverged => {
                "did not converge--results might be invalid!; try increasing work or maxit"
            }
            Stop::Unported(what) => what,
        })
    }
}

/// `irlba(a, nv, tol = tol, svtol = svtol)` with every other argument at its default, drawing
/// from `rng` as R draws from its stream.
pub fn irlba<P: OracleProfile>(
    a: MatRef<'_>,
    nv: usize,
    tol: f64,
    svtol: f64,
    rng: &mut MersenneTwister,
) -> Result<Svd, Stop> {
    let (m, n) = (a.nrow(), a.ncol());
    let k = nv;
    if k == 0 {
        return Err(Stop::NvNotPositive);
    }
    let min_mn = m.min(n);
    if k + 1 > min_mn {
        return Err(Stop::NvTooLarge);
    }
    if k as f64 >= 0.5 * min_mn as f64 {
        return Err(Stop::LargeFraction);
    }
    if !a.data().iter().all(|x| x.is_finite()) {
        return Err(Stop::Unported("irlba of a matrix with NaN or Inf"));
    }
    // `work <= k` cannot hold for `work = nv + 7`, and `k < min(m, n)` keeps the clamped `work`
    // above `k`, so neither of R's adjustments to `k` applies.
    let work = (nv + 7).min(min_mn);
    if min_mn < 6 {
        return tiny(a, k);
    }
    let init: Vec<f64> = (0..n).map(|_| rnorm::<P>(rng, 0.0, 1.0)).collect();
    let out = irlb::<P>(a, k, work, tol, svtol, init, rng)?;
    let d = out.s;
    if tol * d[0] < EPS {
        return Err(Stop::BelowMachineEpsilon);
    }
    if !out.converged {
        return Err(Stop::NotConverged);
    }
    let mut u = out.u;
    u.truncate(m * nv);
    let mut v = out.v;
    v.truncate(n * nv);
    Ok(Svd {
        d,
        u: Mat::from_vec(m, nv, u).expect("m * nv values"),
        v: Mat::from_vec(n, nv, v).expect("n * nv values"),
        iter: out.iter,
        mprod: out.mprod,
    })
}

/// The branch for `min(m, n) < 6`: base `svd(A)`, cut to `k` singular triples, with `iter` and
/// `mprod` 0 and no draw.
fn tiny(a: MatRef<'_>, k: usize) -> Result<Svd, Stop> {
    let np = a.nrow().min(a.ncol());
    let full = lapack::svd(a, np, np).map_err(|_| Stop::Unported("svd() failed"))?;
    let keep: Vec<usize> = (0..k).collect();
    let u = full.u.expect("nu = min(m, n) > 0");
    let v = full.v.expect("nv = min(m, n) > 0");
    Ok(Svd {
        d: full.d[..k].to_vec(),
        u: u.columns(&keep),
        v: v.columns(&keep),
        iter: 0,
        mprod: 0,
    })
}

/// What `irlb` hands back to `IRLB`: `nu` singular values, the `m` by `work` and `n` by `work`
/// buffers whose first `nu` columns are the singular vectors, and its counters.
struct Irlb {
    s: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    iter: i32,
    mprod: i32,
    converged: bool,
}

/// `Y := Y - X t(X) Y` for an `xm` by `xn` matrix `X` (the first `xn` columns of `x`), as two
/// `DGEMV` calls: `T := 1 * t(X) Y + 1 * T` from `T = 0`, then `Y := -1 * X T + 1 * Y`.
fn orthog<P: OracleProfile>(x: &[f64], y: &mut [f64], t: &mut [f64], xm: usize, xn: usize) {
    let t = &mut t[..xn];
    t.fill(0.0);
    for (j, tj) in t.iter_mut().enumerate() {
        let mut temp = 0.0;
        for (&xij, &yi) in x[j * xm..(j + 1) * xm].iter().zip(y.iter()) {
            temp = P::add_mul(FusedSite::RefBlasUpdate, temp, xij, yi);
        }
        *tj += temp;
    }
    for (j, &tj) in t.iter().enumerate() {
        let temp = -tj;
        for (yi, &xij) in y.iter_mut().zip(&x[j * xm..(j + 1) * xm]) {
            *yi = P::add_mul(FusedSite::RefBlasUpdate, *yi, temp, xij);
        }
    }
}

/// `convtests`: whether `nu` singular values have converged, or `S` is 0 (an invariant
/// subspace), and otherwise the subspace size `k` the next restart keeps.
#[allow(clippy::too_many_arguments)]
fn convtests(
    bsz: usize,
    nu: usize,
    tol: f64,
    svtol: f64,
    smax: f64,
    svratio: &[f64],
    residuals: &[f64],
    k: &mut usize,
    s: f64,
) -> bool {
    let len_res = (0..bsz)
        .filter(|&j| residuals[j].abs() < tol * smax && svratio[j] < svtol)
        .count();
    if len_res >= nu || s == 0.0 {
        return true;
    }
    let mut kk = (*k).max(nu + len_res) as isize;
    kk = kk.min(bsz as isize - 3).max(1);
    *k = kk as usize;
    false
}

/// `rnorm(len)` as `irlb` draws it, through R's `rnorm` from inside the C code.
fn rnorm_vec<P: OracleProfile>(rng: &mut MersenneTwister, out: &mut [f64]) {
    for x in out {
        *x = rnorm::<P>(rng, 0.0, 1.0);
    }
}

/// `irlb` for a dense `A` with `restart = 0` and no scale, shift or centre. Returns `Err` for the
/// return codes R does not hand back as a result.
fn irlb<P: OracleProfile>(
    a: MatRef<'_>,
    nu: usize,
    work: usize,
    tol: f64,
    svtol: f64,
    init: Vec<f64>,
    rng: &mut MersenneTwister,
) -> Result<Irlb, Stop> {
    let (m, n) = (a.nrow(), a.ncol());
    let col = |j: usize, len: usize| j * len..(j + 1) * len;
    let mut v = vec![0.0; n * work];
    v[..n].copy_from_slice(&init);
    let mut w = vec![0.0; m * work];
    let mut f = vec![0.0; n];
    let mut b = vec![0.0; work * work];
    let mut bu = vec![0.0; work * work];
    let mut bv = vec![0.0; work * work];
    let mut bs = vec![0.0; work];
    let mut res = vec![0.0; work];
    let mut svratio = vec![0.0; work];
    let mut t = vec![0.0; work];
    let mut k = 0usize;
    let mut mprod = 0i32;
    let mut iter = 0usize;
    let mut converged = false;

    while iter < MAXIT {
        let mut j = 0;
        if iter == 0 {
            let d = dnrm2::<P>(n, &v, 1);
            if d < EPS2 {
                return Err(Stop::Unported(
                    "irlba's C path returned -1 (start vector of norm below eps2)",
                ));
            }
            dscal(n, 1.0 / d, &mut v, 1);
        } else {
            j = k;
        }
        dgemv_n::<P>(a, &v[col(j, n)], &mut w[col(j, m)], 1);
        mprod += 1;
        if iter > 0 {
            let (x, y) = w.split_at_mut(j * m);
            orthog::<P>(x, &mut y[..m], &mut t, m, j);
        }
        let mut s = dnrm2::<P>(m, &w[col(j, m)], 1);
        if s < EPS2 && j == 0 {
            return Err(Stop::NullSpaceStart);
        }
        dscal(m, 1.0 / s, &mut w[col(j, m)], 1);

        // The Lanczos process.
        while j < work {
            dgemv_t::<P>(a, &w[col(j, m)], &mut f, 1);
            mprod += 1;
            daxpy::<P>(-s, &v[col(j, n)], &mut f);
            orthog::<P>(&v, &mut f, &mut t, n, j + 1);

            if j + 1 < work {
                let mut r_f = dnrm2::<P>(n, &f, 1);
                let mut r = 1.0 / r_f;
                if r_f < EPS2 {
                    rnorm_vec::<P>(rng, &mut f);
                    orthog::<P>(&v, &mut f, &mut t, n, j + 1);
                    r_f = dnrm2::<P>(n, &f, 1);
                    r = 1.0 / r_f;
                    r_f = 0.0;
                }
                v[col(j + 1, n)].copy_from_slice(&f);
                dscal(n, r, &mut v[col(j + 1, n)], 1);
                b[j * work + j] = s;
                b[(j + 1) * work + j] = r_f;
                {
                    let (head, tail) = w.split_at_mut((j + 1) * m);
                    dgemv_n::<P>(a, &v[col(j + 1, n)], &mut tail[..m], 1);
                    mprod += 1;
                    // One step of classical Gram-Schmidt, then full reorthogonalisation.
                    daxpy::<P>(-r_f, &head[j * m..], &mut tail[..m]);
                    orthog::<P>(head, &mut tail[..m], &mut t, m, j + 1);
                }
                s = dnrm2::<P>(m, &w[col(j + 1, m)], 1);
                let ss = 1.0 / s;
                if s < EPS2 {
                    let (head, tail) = w.split_at_mut((j + 1) * m);
                    let wj1 = &mut tail[..m];
                    rnorm_vec::<P>(rng, wj1);
                    orthog::<P>(head, wj1, &mut t, m, j + 1);
                    s = dnrm2::<P>(m, wj1, 1);
                    dscal(m, 1.0 / s, wj1, 1);
                    s = 0.0;
                } else {
                    dscal(m, ss, &mut w[col(j + 1, m)], 1);
                }
            } else {
                b[j * work + j] = s;
            }
            j += 1;
        }

        bu.copy_from_slice(&b);
        // irlb ignores INFO.
        susie_lapack::dgesdd_o_square(work, &mut bu, &mut bs, &mut bv)
            .map_err(|_| Stop::Unported("irlba's projected matrix holds NaN or Inf"))?;
        let mut r_f = dnrm2::<P>(n, &f, 1);
        dscal(n, 1.0 / r_f, &mut f, 1);
        if r_f < EPS2 {
            r_f = 0.0;
        }

        let mut smax = 0.0;
        for jj in 0..j {
            if bs[jj] > smax {
                smax = bs[jj];
            }
            svratio[jj] = (svratio[jj] - bs[jj]).abs() / bs[jj];
        }
        for kk in 0..j {
            res[kk] = r_f * bu[kk * work + (j - 1)];
        }
        converged = convtests(j, nu, tol, svtol, smax, &svratio, &res, &mut k, s);
        if converged {
            iter += 1;
            break;
        }
        svratio[..j].copy_from_slice(&bs[..j]);

        // V := V t(BV[1:k, ]) with F appended; B := [diag(BS[1:k]) res[1:k]].
        let bvk = Mat::from_vec(
            k,
            j,
            (0..j)
                .flat_map(|l| bv[l * work..l * work + k].iter().copied())
                .collect(),
        )
        .expect("k * j values");
        let vj = MatRef::new(n, j, &v[..n * j]).expect("n * j values");
        let v1 = dgemm_nt::<P>(vj, bvk.as_ref(), 1);
        v[..n * k].copy_from_slice(v1.data());
        v[n * k..n * (k + 1)].copy_from_slice(&f);
        b.fill(0.0);
        for jj in 0..k {
            b[jj * work + jj] = bs[jj];
            b[k * work + jj] = res[jj];
        }

        // Update the left approximate singular vectors.
        let wj = MatRef::new(m, j, &w[..m * j]).expect("m * j values");
        let buk = MatRef::new(j, k, &bu[..j * k]).expect("j * k values");
        let u1 = dgemm_nn::<P>(wj, buk, 1);
        w[..m * k].copy_from_slice(u1.data());
        iter += 1;
    }

    // Results.
    let s_out = bs[..nu].to_vec();
    let w_all = MatRef::new(m, work, &w).expect("m * work values");
    let bu_nu = MatRef::new(work, nu, &bu[..work * nu]).expect("work * nu values");
    let u_nu = dgemm_nn::<P>(w_all, bu_nu, 1);
    let mut u = vec![0.0; m * work];
    u[..m * nu].copy_from_slice(u_nu.data());
    let bv_nu = Mat::from_vec(
        nu,
        work,
        (0..work)
            .flat_map(|l| bv[l * work..l * work + nu].iter().copied())
            .collect(),
    )
    .expect("nu * work values");
    let v_all = MatRef::new(n, work, &v).expect("n * work values");
    let v1 = dgemm_nt::<P>(v_all, bv_nu.as_ref(), 1);
    v[..n * nu].copy_from_slice(v1.data());

    Ok(Irlb {
        s: s_out,
        u,
        v,
        iter: iter as i32,
        mprod,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::profile::Binary64;

    fn matrix(m: usize, n: usize, seed: i32) -> Mat {
        let mut rng = MersenneTwister::set_seed(seed);
        Mat::from_vec(m, n, (0..m * n).map(|_| rng.unif_rand()).collect()).expect("m * n")
    }

    #[test]
    fn eps2_is_eps_to_the_four_fifths() {
        let ratio = EPS2 / EPS.powf(0.8);
        assert!((ratio - 1.0).abs() < 4.0 * EPS, "{ratio}");
    }

    #[test]
    fn irlba_finds_the_leading_singular_values() {
        let a = matrix(40, 15, 7);
        let mut rng = MersenneTwister::set_seed(1);
        let fit = irlba::<Binary64>(a.as_ref(), 3, 1e-8, 1e-8, &mut rng).expect("converges");
        let full = lapack::svd(a.as_ref(), 15, 15).expect("svd");
        for (x, y) in fit.d.iter().zip(&full.d) {
            assert!((x - y).abs() < 1e-8 * full.d[0], "{x} {y}");
        }
        assert_eq!(
            (fit.u.nrow(), fit.u.ncol(), fit.v.nrow(), fit.v.ncol()),
            (40, 3, 15, 3)
        );
    }

    #[test]
    fn argument_checks_stop_before_any_draw() {
        let a = matrix(30, 6, 3);
        let mut rng = MersenneTwister::set_seed(5);
        let before = rng.state();
        for (nv, stop) in [
            (0, Stop::NvNotPositive),
            (6, Stop::NvTooLarge),
            (3, Stop::LargeFraction),
        ] {
            assert_eq!(
                irlba::<Binary64>(a.as_ref(), nv, 1.0, 1e-8, &mut rng),
                Err(stop)
            );
            assert_eq!(rng.state(), before);
        }
    }

    #[test]
    fn a_tiny_problem_takes_base_svd_without_drawing() {
        let a = matrix(30, 5, 3);
        let mut rng = MersenneTwister::set_seed(5);
        let before = rng.state();
        let fit = irlba::<Binary64>(a.as_ref(), 2, 1.0, 1e-8, &mut rng).expect("svd");
        assert_eq!(rng.state(), before);
        assert_eq!((fit.iter, fit.mprod, fit.d.len()), (0, 0, 2));
    }

    #[test]
    fn a_tiny_matrix_starts_in_the_null_space() {
        let mut a = matrix(30, 12, 3);
        a.data_mut().iter_mut().for_each(|x| *x *= 1e-20);
        let mut rng = MersenneTwister::set_seed(5);
        assert_eq!(
            irlba::<Binary64>(a.as_ref(), 2, 1.0, 1e-8, &mut rng),
            Err(Stop::NullSpaceStart)
        );
    }

    #[test]
    fn a_zero_svtol_never_converges() {
        let a = matrix(40, 12, 4);
        let mut rng = MersenneTwister::set_seed(5);
        assert_eq!(
            irlba::<Binary64>(a.as_ref(), 2, 1.0, 0.0, &mut rng),
            Err(Stop::NotConverged)
        );
    }
}
