//! `mr_ash_rss_cpp` and its R frontend `mr.ash.rss`, the variational fit from summary statistics.
//!
//! Derived from: susieR 2.0.0 `R/mr.ash.rss.R` (`mr.ash.rss`) and `src/mr_ash_rss.h`
//! (`mr_ash_rss`, `mr_ash_sufficient`, `bayes_mix_sufficient`, `bayes_ridge_sufficient`,
//! `softmax_rss`, `rescale_post_mean_covar`).
//!
//! The C++ code rebuilds the whole vector `XTrbar` twice per coordinate. Here each element
//! takes the same two updates in the same order in one pass, and the log of the mixture
//! weights is taken once a sweep instead of once per coordinate. Neither changes a bit.
//!
//! One sum cannot be reproduced. `bayes_mix_sufficient` adds up `w0 % exp(logbf - max)` with
//! Armadillo's `accu`, which from 320 mixture components on splits the sum across OpenMP
//! threads and adds the parts, so the ELBO then depends on how many threads the R process has.
//! [`mr_ash_rss`] refuses that case when the ELBO is computed.

use super::{cpp11_int, refuse_unstable_armadillo};
use crate::data::messages::{Error, unsupported};
use crate::rmath::arma::{
    OPENMP_THRESHOLD, accumulate, converged, direct_max, dot, gemv, pairwise, quad_form,
    softmax_in_place,
};
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::profile::OracleProfile;

pub struct RssInput<'a> {
    /// Empty when the caller has no standard errors.
    pub shat: &'a [f64],
    pub z: &'a [f64],
    pub r: MatRef<'a>,
    pub var_y: f64,
    pub n: i32,
    pub sigma2_e: f64,
    pub s0: &'a [f64],
    pub w0: &'a [f64],
    /// Empty for a start from zero.
    pub mu1_init: &'a [f64],
    pub tol: f64,
    pub max_iter: usize,
    pub update_w0: bool,
    pub update_sigma: bool,
    pub compute_elbo: bool,
    pub standardize: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RssOutput {
    pub mu1: Vec<f64>,
    pub sigma2_1: Vec<f64>,
    /// `p` by `K` posterior mixture weights.
    pub w1: Mat,
    pub sigma2_e: f64,
    pub w0: Vec<f64>,
    pub elbo: f64,
    pub iter: usize,
    pub varobj: Vec<f64>,
    /// The loop stopped at `max_iter` without converging, where the C++ code writes
    /// "Max number of iterations reached. Try increasing max_iter." to standard error.
    pub hit_max_iter: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RssError {
    /// 320 or more mixture components with the ELBO computed: susieR's ELBO then depends on
    /// the OpenMP thread count.
    ElboDependsOnThreads,
    /// No iteration ran, so there is no objective to return.
    NoIteration,
    /// Input slices or matrix dimensions disagree.
    InvalidDimensions,
}

/// The buffers one `bayes_mix_sufficient` call fills, kept across coordinates.
struct Mix {
    logbf: Vec<f64>,
    mu1_k: Vec<f64>,
    sigma2_1_k: Vec<f64>,
    w1: Vec<f64>,
}

/// `bayes_mix_sufficient`: returns `(mu1, sigma2_1, logbf)` and leaves `w1` in `mix.w1`.
/// `log_w0` holds `log(w0)`.
#[allow(clippy::too_many_arguments)]
fn bayes_mix<P: OracleProfile>(
    mix: &mut Mix,
    xtx: f64,
    xty: f64,
    sigma2_e: f64,
    w0: &[f64],
    log_w0: &[f64],
    sigma2_0: &[f64],
    compute_elbo: bool,
) -> (f64, f64, f64) {
    let k = sigma2_0.len();
    // `bayes_ridge_sufficient` for each component, whose prior variance is `sigma2_e * s0`.
    let bhat = xty / xtx;
    let s2 = sigma2_e / xtx;
    let bhat2 = bhat * bhat;
    for (i, &s0) in sigma2_0.iter().enumerate() {
        let prior = sigma2_e * s0;
        let sigma2_1 = 1.0 / (1.0 / s2 + 1.0 / prior);
        mix.mu1_k[i] = sigma2_1 / s2 * bhat;
        mix.sigma2_1_k[i] = sigma2_1;
        mix.logbf[i] = (s2 / (prior + s2)).ln() / 2.0 + (bhat2 / s2 - bhat2 / (prior + s2)) / 2.0;
    }

    // `softmax_rss(logbf + log(w0))`.
    for ((w, &lbf), &lw) in mix.w1.iter_mut().zip(&mix.logbf).zip(log_w0) {
        *w = lbf + lw;
    }
    softmax_in_place(&mut mix.w1);

    let mu1 = dot::<P>(&mix.w1, &mix.mu1_k);
    let second = pairwise(k, |i| {
        mix.w1[i] * (mix.mu1_k[i] * mix.mu1_k[i] + mix.sigma2_1_k[i])
    });
    let sigma2_1 = second - mu1 * mu1;

    let logbf = if compute_elbo {
        let u = direct_max(&mix.logbf);
        u + pairwise(k, |i| w0[i] * (mix.logbf[i] - u).exp()).ln()
    } else {
        0.0
    };
    (mu1, sigma2_1, logbf)
}

/// `mr_ash_sufficient`.
#[allow(clippy::too_many_arguments)]
fn sufficient<P: OracleProfile>(
    xty: &[f64],
    xtx: MatRef<'_>,
    yty: f64,
    n: i32,
    mut sigma2_e: f64,
    sigma2_0: &[f64],
    w0: &[f64],
    mu1_init: &[f64],
    input: &RssInput<'_>,
) -> RssOutput {
    let p = xtx.ncol();
    let k = sigma2_0.len();
    let nf = f64::from(n);
    let pf = p as f64;
    let max_iter = input.max_iter;
    let mut w0 = w0.to_vec();
    let mut mu1 = mu1_init.to_vec();
    let mut sigma2_1 = vec![0.0; p];
    let mut w1 = vec![0.0; p * k];
    let mut varobj = vec![0.0; max_iter];
    let mut elbo = 0.0;
    let mut t = 0usize;
    let mut hit_max_iter = false;

    let mut mu1_prev = vec![0.0; p];
    let mut xtrbar = vec![0.0; p];
    let mut log_w0 = vec![0.0; k];
    let mut mix = Mix {
        logbf: vec![0.0; k],
        mu1_k: vec![0.0; k],
        sigma2_1_k: vec![0.0; k],
        w1: vec![0.0; k],
    };

    loop {
        let mut var_part_erss = 0.0;
        let mut neg_kl = 0.0;
        t += 1;
        if t > max_iter {
            t = max_iter;
            hit_max_iter = true;
            break;
        }

        mu1_prev.copy_from_slice(&mu1);

        // `XTrbar = XTy - XTX * mu1`.
        gemv::<P>(xtx, &mu1, &mut xtrbar, false);
        for (v, &y) in xtrbar.iter_mut().zip(xty) {
            *v = y - *v;
        }
        for (l, &w) in log_w0.iter_mut().zip(&w0) {
            *l = w.ln();
        }

        for j in 0..p {
            let col = xtx.col(j);
            let old = mu1[j];
            let xtx_jj = col[j];
            // Element `j` of `XTrbar_j = XTrbar + XTX.col(j) * mu1[j]`.
            let xtrbar_j = xtrbar[j] + xtx_jj * old;

            let (new, s21, logbf) = bayes_mix::<P>(
                &mut mix,
                xtx_jj,
                xtrbar_j,
                sigma2_e,
                &w0,
                &log_w0,
                sigma2_0,
                input.compute_elbo,
            );
            mu1[j] = new;
            sigma2_1[j] = s21;
            for (c, &v) in mix.w1.iter().enumerate() {
                w1[c * p + j] = v;
            }

            if input.compute_elbo {
                var_part_erss += s21 * xtx_jj;
                neg_kl += logbf
                    + (1.0 / (2.0 * sigma2_e))
                        * (-2.0 * xtrbar_j * new + (xtx_jj * (s21 + new * new)));
            }

            // `XTrbar = XTrbar_j - XTX.col(j) * mu1[j]`.
            for (v, &c) in xtrbar.iter_mut().zip(col) {
                *v = (*v + c * old) - c * new;
            }
        }

        if input.update_w0 {
            for (c, w) in w0.iter_mut().enumerate() {
                *w = accumulate(&w1[c * p..(c + 1) * p]) / pf;
            }
        }

        if input.compute_elbo {
            let erss = yty - 2.0 * dot::<P>(xty, &mu1) + quad_form::<P>(xtx, &mu1) + var_part_erss;
            elbo = -0.5 * nf.ln()
                - 0.5 * nf * (2.0 * std::f64::consts::PI * sigma2_e).ln()
                - (1.0 / (2.0 * sigma2_e)) * erss
                + neg_kl;
        }
        varobj[t - 1] = elbo;

        if input.update_sigma {
            sigma2_e = (yty - dot::<P>(xty, &mu1)) / nf;
        }

        if t >= 2 && converged::<P>(&mu1_prev, &mu1, input.tol) {
            break;
        }
    }

    varobj.truncate(t);
    RssOutput {
        mu1,
        sigma2_1,
        w1: Mat::from_vec(p, k, w1).expect("p by K"),
        sigma2_e,
        w0,
        elbo,
        iter: t,
        varobj,
        hit_max_iter,
    }
}

/// Raw compiled `mr_ash_rss_cpp` kernel. Validates dimensions before executing.
pub fn mr_ash_rss_cpp<P: OracleProfile>(input: &RssInput<'_>) -> Result<RssOutput, RssError> {
    let p = input.z.len();
    let k = input.s0.len();
    if p == 0
        || k == 0
        || input.r.nrow() != p
        || input.r.ncol() != p
        || input.w0.len() != k
        || (!input.shat.is_empty() && input.shat.len() != p)
        || (!input.mu1_init.is_empty() && input.mu1_init.len() != p)
    {
        return Err(RssError::InvalidDimensions);
    }
    if input.max_iter == 0 {
        return Err(RssError::NoIteration);
    }
    if input.compute_elbo && k >= OPENMP_THRESHOLD {
        return Err(RssError::ElboDependsOnThreads);
    }
    let n = input.n;
    // `n - 1` is an `int` in the C++ code and wraps as one.
    let n1 = f64::from(n.wrapping_sub(1));
    let nf = f64::from(n);
    let r = input.r;

    let mut mu1_init = if input.mu1_init.is_empty() {
        vec![0.0; p]
    } else {
        input.mu1_init.to_vec()
    };

    // The PVE-adjusted z scores: `std::isfinite(n)` holds for every `int`.
    let adj: Vec<f64> = input.z.iter().map(|&z| n1 / (z * z + nf - 2.0)).collect();
    let z_use: Vec<f64> = input
        .z
        .iter()
        .zip(&adj)
        .map(|(&z, &a)| z * a.sqrt())
        .collect();

    let mut var_y = input.var_y;
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];
    if var_y.is_finite() && !input.shat.is_empty() {
        let shat = input.shat;
        let d: Vec<f64> = (0..p)
            .map(|i| (var_y * adj[i] / (shat[i] * shat[i])).sqrt())
            .collect();
        // `diagmat(d) * R * diagmat(d)`, rows scaled first, then columns.
        let mut scaled = vec![0.0; p * p];
        for j in 0..p {
            let col = r.col(j);
            for i in 0..p {
                scaled[j * p + i] = (d[i] * col[i]) * d[j];
            }
        }
        // `0.5 * (XtX + XtX.t())`.
        for j in 0..p {
            for i in 0..p {
                xtx[j * p + i] = 0.5 * (scaled[j * p + i] + scaled[i * p + j]);
            }
        }
        for i in 0..p {
            xty[i] = z_use[i] * adj[i].sqrt() * (var_y / shat[i]);
        }
    } else {
        // The effects are on the standardized scale of X and y.
        for (out, &v) in xtx.iter_mut().zip(r.data()) {
            *out = v * n1;
        }
        let root = n1.sqrt();
        for (out, &z) in xty.iter_mut().zip(&z_use) {
            *out = z * root;
        }
        var_y = 1.0;
    }

    let mut sx = vec![1.0; p];
    if input.standardize {
        for i in 0..p {
            let s = (xtx[i * p + i] / n1).sqrt();
            sx[i] = if s == 0.0 { 1.0 } else { s };
        }
        let inv: Vec<f64> = sx.iter().map(|&s| 1.0 / s).collect();
        for j in 0..p {
            for i in 0..p {
                xtx[j * p + i] = (inv[i] * xtx[j * p + i]) * inv[j];
            }
        }
        for i in 0..p {
            xty[i] /= sx[i];
            mu1_init[i] *= sx[i];
        }
    }

    let xtx_ref = MatRef::new(p, p, &xtx).expect("XtX is p by p");
    let mut fit = sufficient::<P>(
        &xty,
        xtx_ref,
        var_y * n1,
        n,
        input.sigma2_e,
        input.s0,
        input.w0,
        &mu1_init,
        input,
    );

    if input.standardize {
        let RssOutput { mu1, sigma2_1, .. } = &mut fit;
        for i in 0..p {
            mu1[i] /= sx[i];
            sigma2_1[i] /= sx[i] * sx[i];
        }
    }
    Ok(fit)
}

/// The arguments of `mr.ash.rss` after `bhat`, `shat`, `R`, `var_y`, `n`, `s0` and `w0`.
#[derive(Clone, Copy, Debug)]
pub struct MrAshRssOptions<'a> {
    pub sigma2_e: Option<f64>,
    /// `None` (or empty) for a start from zero.
    pub mu1_init: Option<&'a [f64]>,
    pub tol: f64,
    /// R's number, converted to an `int` where `mr_ash_rss_cpp` receives it.
    pub max_iter: f64,
    /// `None` (or empty) for `bhat / shat`.
    pub z: Option<&'a [f64]>,
    pub update_w0: bool,
    pub update_sigma: bool,
    pub compute_elbo: bool,
    pub standardize: bool,
}

impl Default for MrAshRssOptions<'_> {
    fn default() -> Self {
        MrAshRssOptions {
            sigma2_e: None,
            mu1_init: None,
            tol: 1e-8,
            max_iter: 1e5,
            z: None,
            update_w0: true,
            update_sigma: true,
            compute_elbo: true,
            standardize: false,
        }
    }
}

/// `mr.ash.rss(bhat, shat, R, var_y, n, s0, w0, ...)`. `var_y` is `None` for R's `NULL`, and
/// `n` is R's number, converted to an `int` where `mr_ash_rss_cpp` receives it.
///
/// susieR's compiled code writes the fitted weights into the caller's `w0` vector. The port
/// leaves its inputs alone and returns the weights only.
#[allow(clippy::too_many_arguments)]
pub fn fit_rss<P: OracleProfile>(
    bhat: &[f64],
    shat: &[f64],
    r: MatRef<'_>,
    var_y: Option<f64>,
    n: f64,
    s0: &[f64],
    w0: &[f64],
    opts: &MrAshRssOptions<'_>,
) -> Result<RssOutput, Error> {
    refuse_unstable_armadillo::<P>()?;
    let var_y = var_y.unwrap_or(f64::INFINITY);
    let mu1_init = opts.mu1_init.unwrap_or(&[]);
    let opt_z = opts.z.unwrap_or(&[]);
    let ratio: Vec<f64>;
    let z = if opt_z.is_empty() {
        if bhat.len() != shat.len() {
            return Err(unsupported(
                "mr.ash.rss without z and with bhat and shat of different lengths",
            ));
        }
        ratio = bhat.iter().zip(shat).map(|(&b, &s)| b / s).collect();
        &ratio[..]
    } else {
        opt_z
    };
    let p = z.len();
    let sigma2_e = opts
        .sigma2_e
        .unwrap_or(if var_y.is_finite() { var_y } else { 1.0 });
    // The arguments reach C++ in this order.
    let n = cpp11_int(n)?;
    let max_iter = cpp11_int(opts.max_iter)?;
    if max_iter < 1 {
        return Err(unsupported("mr.ash.rss with max_iter below 1"));
    }

    if p == 0 {
        return Err(unsupported("mr.ash.rss without a variable"));
    }
    if r.nrow() != p || r.ncol() != p {
        return Err(unsupported(
            "mr.ash.rss with an R that is not square with one row per z score",
        ));
    }
    if !shat.is_empty() && shat.len() != p {
        return Err(unsupported(
            "mr.ash.rss with a shat whose length differs from that of z",
        ));
    }
    if !mu1_init.is_empty() && mu1_init.len() != p {
        return Err(unsupported(
            "mr.ash.rss with a mu1_init whose length differs from that of z",
        ));
    }
    if s0.is_empty() || s0.len() != w0.len() {
        return Err(unsupported(
            "mr.ash.rss with s0 and w0 that are empty or differ in length",
        ));
    }
    if ![z, shat, r.data(), s0, w0, mu1_init]
        .iter()
        .all(|v| v.iter().all(|x| !x.is_nan()))
    {
        return Err(unsupported("mr.ash.rss with a missing value in its inputs"));
    }

    mr_ash_rss_cpp::<P>(&RssInput {
        shat,
        z,
        r,
        var_y,
        n,
        sigma2_e,
        s0,
        w0,
        mu1_init,
        tol: opts.tol,
        max_iter: max_iter as usize,
        update_w0: opts.update_w0,
        update_sigma: opts.update_sigma,
        compute_elbo: opts.compute_elbo,
        standardize: opts.standardize,
    })
    .map_err(|e| match e {
        RssError::ElboDependsOnThreads => unsupported(
            "mr.ash.rss with 320 or more mixture components and compute_ELBO = TRUE, where \
             susieR's ELBO depends on its OpenMP thread count,",
        ),
        RssError::NoIteration => unsupported("mr.ash.rss with max_iter below 1"),
        RssError::InvalidDimensions => Error::Invalid("inconsistent mr_ash_rss dimensions".into()),
    })
}
