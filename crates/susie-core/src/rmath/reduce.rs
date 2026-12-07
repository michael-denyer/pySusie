//! R's reductions in R's operation order.
//!
//! Derived from: R 4.5.2 `src/main/summary.c` (`rsum`, `rprod`, `real_mean`, `do_summary`),
//! `src/main/array.c` (`do_colsum`), `src/main/cum.c` (`cumsum`, `handleNaN`),
//! `src/library/stats/src/cov.c` (`cov_na_1`, `cov_complete1`, `MEAN`, `MEAN_`),
//! `src/library/base/R/scale.R` (`scale.default`), and matrixStats 1.5.0
//! `src/rowVars_lowlevel_template.h` (`rowVars_dbl`).

use super::mat::{Mat, MatRef};
use super::profile::{FusedSite, LongDouble, OracleProfile};
use super::{NA_REAL, is_na};

fn ld_zero<P: OracleProfile>() -> P::LongDouble {
    P::LongDouble::from_f64(0.0)
}

/// The end of `rsum` and `rprod`: values beyond `DBL_MAX` in long double become infinite
/// rather than rounding to `DBL_MAX`.
fn clamp_to_double<L: LongDouble>(s: L) -> f64 {
    if s.gt_f64(f64::MAX) {
        f64::INFINITY
    } else if s.lt_f64(-f64::MAX) {
        f64::NEG_INFINITY
    } else {
        s.to_f64()
    }
}

/// `sum(x, na.rm = na_rm)` for one double vector.
pub fn sum<P: OracleProfile>(x: &[f64], na_rm: bool) -> f64 {
    let s = if na_rm {
        x.iter()
            .filter(|v| !v.is_nan())
            .fold(ld_zero::<P>(), |s, &v| s.add_f64(v))
    } else {
        ld_zero::<P>().add_slice(x)
    };
    // do_summary starts its double accumulator at 0 and adds each argument's `rsum`.
    0.0 + clamp_to_double(s)
}

/// `prod(x, na.rm = na_rm)` for one double vector.
pub fn prod<P: OracleProfile>(x: &[f64], na_rm: bool) -> f64 {
    let one = P::LongDouble::from_f64(1.0);
    let s = if na_rm {
        x.iter()
            .filter(|v| !v.is_nan())
            .fold(one, |s, &v| s.mul_f64(v))
    } else {
        one.mul_slice(x)
    };
    1.0 * clamp_to_double(s)
}

/// `mean(x, na.rm = na_rm)` for a double vector: `real_mean`'s two passes, after `mean.default`
/// drops NA and NaN values when `na_rm` is set.
pub fn mean<P: OracleProfile>(x: &[f64], na_rm: bool) -> f64 {
    if na_rm {
        let kept: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
        real_mean::<P>(&kept)
    } else {
        real_mean::<P>(x)
    }
}

fn real_mean<P: OracleProfile>(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mut s = ld_zero::<P>().add_slice(x);
    let finite_s = s.to_f64().is_finite();
    if finite_s {
        s = s.div_f64(n);
    } else {
        // The sum overflowed: add terms divided by n, each division in double.
        s = x.iter().fold(ld_zero::<P>(), |s, &v| s.add_f64(v / n));
    }
    if finite_s && s.to_f64().is_finite() {
        let t = x
            .iter()
            .fold(ld_zero::<P>(), |t, &v| t.add(P::LongDouble::f64_sub(v, s)));
        s = s.add(t.div_f64(n));
    } else if s.to_f64().is_finite() {
        let t = x.iter().fold(ld_zero::<P>(), |t, &v| {
            t.add(P::LongDouble::f64_sub(v, s).div_f64(n))
        });
        s = s.add(t);
    }
    s.to_f64()
}

/// The long double sum of the non-NaN entries of `col` and their count.
fn sum_non_nan<P: OracleProfile>(col: &[f64]) -> (P::LongDouble, usize) {
    col.iter()
        .filter(|v| !v.is_nan())
        .fold((ld_zero::<P>(), 0), |(s, c), &v| (s.add_f64(v), c + 1))
}

/// `colSums(x, na.rm = na_rm)`.
pub fn col_sums<P: OracleProfile>(x: MatRef<'_>, na_rm: bool) -> Vec<f64> {
    (0..x.ncol())
        .map(|j| {
            let col = x.col(j);
            if na_rm {
                sum_non_nan::<P>(col).0
            } else {
                ld_zero::<P>().add_slice(col)
            }
            .to_f64()
        })
        .collect()
}

/// `colMeans(x, na.rm = na_rm)`: one pass, the long double sum divided by the count in long
/// double, unlike `mean`.
pub fn col_means<P: OracleProfile>(x: MatRef<'_>, na_rm: bool) -> Vec<f64> {
    (0..x.ncol())
        .map(|j| {
            let col = x.col(j);
            let (s, cnt) = if na_rm {
                sum_non_nan::<P>(col)
            } else {
                (ld_zero::<P>().add_slice(col), col.len())
            };
            s.div_f64(cnt as f64).to_f64()
        })
        .collect()
}

/// Row accumulators in long double, updated column by column as `do_colsum` does for rows,
/// with the per-row count of non-NaN entries when `na_rm` is set.
fn row_accumulate<P: OracleProfile>(
    x: MatRef<'_>,
    na_rm: bool,
) -> (Vec<P::LongDouble>, Vec<usize>) {
    let n = x.nrow();
    let mut acc = vec![ld_zero::<P>(); n];
    let mut cnt = vec![0usize; if na_rm { n } else { 0 }];
    for j in 0..x.ncol() {
        let col = x.col(j);
        if na_rm {
            for (i, &v) in col.iter().enumerate() {
                if !v.is_nan() {
                    acc[i] = acc[i].add_f64(v);
                    cnt[i] += 1;
                }
            }
        } else {
            P::LongDouble::add_elementwise(&mut acc, col);
        }
    }
    (acc, cnt)
}

/// `rowSums(x, na.rm = na_rm)`.
pub fn row_sums<P: OracleProfile>(x: MatRef<'_>, na_rm: bool) -> Vec<f64> {
    row_accumulate::<P>(x, na_rm)
        .0
        .into_iter()
        .map(LongDouble::to_f64)
        .collect()
}

/// `rowMeans(x, na.rm = na_rm)`.
pub fn row_means<P: OracleProfile>(x: MatRef<'_>, na_rm: bool) -> Vec<f64> {
    let (acc, cnt) = row_accumulate::<P>(x, na_rm);
    let p = x.ncol() as f64;
    acc.into_iter()
        .enumerate()
        .map(|(i, s)| s.div_f64(if na_rm { cnt[i] as f64 } else { p }).to_f64())
        .collect()
}

/// `cumsum(x)` for a double vector. Once a NaN enters the running sum, every later entry is NaN,
/// or NA from the first NA onward, as `handleNaN` rewrites it.
pub fn cumsum<P: OracleProfile>(x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    let s = ld_zero::<P>().cumsum_slice(x, &mut out);
    if s.is_nan() {
        let (mut has_nan, mut has_na) = (false, false);
        for (o, &v) in out.iter_mut().zip(x) {
            has_nan = has_nan || v.is_nan();
            has_na = has_na || (has_nan && is_na(v));
            if has_na {
                *o = NA_REAL;
            } else if has_nan {
                *o = f64::NAN;
            }
        }
    }
    out
}

/// `var(x, na.rm = na_rm)` for a double vector.
///
/// Without `na_rm` this is `cov.c`'s `cov_na_1` ("everything"); with it, `cov_complete1`
/// `cov.c`'s `MEAN_`: the two-pass mean in long double, rounded to double.
pub(super) fn cov_mean<P: OracleProfile>(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mut tmp = ld_zero::<P>().add_slice(x).div_f64(n);
    if tmp.to_f64().is_finite() {
        let s = x.iter().fold(ld_zero::<P>(), |s, &v| {
            s.add(P::LongDouble::f64_sub(v, tmp))
        });
        tmp = tmp.add(s.div_f64(n));
    }
    tmp.to_f64()
}

/// `var(x, na.rm = na_rm)` for a double vector: `cov_na_1` with `everything` (`!na_rm`) or
/// ("na.or.complete"). Both take a two-pass mean in long double, round it to double, then sum
/// squared deviations in long double.
pub fn var<P: OracleProfile>(x: &[f64], na_rm: bool) -> f64 {
    let kept: Vec<f64>;
    let obs = if na_rm {
        kept = x.iter().copied().filter(|v| !v.is_nan()).collect();
        &kept[..]
    } else {
        if x.len() <= 1 || x.iter().any(|v| v.is_nan()) {
            return NA_REAL;
        }
        x
    };
    if obs.len() <= 1 {
        return NA_REAL;
    }
    let n = obs.len() as f64;
    let xm = cov_mean::<P>(obs);
    // The index from which the squared deviations are fused.
    let fused_from = if na_rm {
        if P::fuses(FusedSite::CovCompleteSum) {
            0
        } else {
            obs.len()
        }
    } else if P::fuses(FusedSite::CovEverythingBlocks) {
        obs.len() - obs.len() % 8
    } else {
        obs.len()
    };
    let ss = obs.iter().enumerate().fold(ld_zero::<P>(), |s, (k, &v)| {
        let d = P::LongDouble::from_f64(v).sub_f64(xm);
        if k >= fused_from {
            // Only a build whose long double is binary64 fuses, so the conversions are exact.
            let d = d.to_f64();
            P::LongDouble::from_f64(d.mul_add(d, s.to_f64()))
        } else {
            s.add(d.mul(d))
        }
    });
    ss.div_f64(n - 1.0).to_f64()
}

/// `sd(x, na.rm = na_rm)`: the square root of `var`.
pub fn sd<P: OracleProfile>(x: &[f64], na_rm: bool) -> f64 {
    var::<P>(x, na_rm).sqrt()
}

/// The result of `scale(x, center, scale)` with logical `center` and `scale`.
#[derive(Clone, Debug, PartialEq)]
pub struct Scaled {
    pub x: Mat,
    /// The `scaled:center` attribute, present when `center` was `TRUE`.
    pub center: Option<Vec<f64>>,
    /// The `scaled:scale` attribute, present when `scale` was `TRUE`.
    pub scale: Option<Vec<f64>>,
}

/// `scale(x, center, scale)` for a numeric matrix and logical `center` and `scale`.
pub fn scale<P: OracleProfile>(x: MatRef<'_>, center: bool, scale: bool) -> Scaled {
    let nrow = x.nrow();
    let mut out = x.data().to_vec();
    let center = center.then(|| col_means::<P>(x, true));
    if let Some(cm) = &center {
        for (j, &m) in cm.iter().enumerate() {
            for v in &mut out[j * nrow..(j + 1) * nrow] {
                *v -= m;
            }
        }
    }
    let scale = scale.then(|| {
        (0..x.ncol())
            .map(|j| {
                let sq: Vec<f64> = out[j * nrow..(j + 1) * nrow]
                    .iter()
                    .filter(|v| !v.is_nan())
                    .map(|&v| v * v)
                    .collect();
                let denom = 1f64.max(sq.len() as f64 - 1.0);
                (sum::<P>(&sq, false) / denom).sqrt()
            })
            .collect::<Vec<f64>>()
    });
    if let Some(sc) = &scale {
        for (j, &s) in sc.iter().enumerate() {
            for v in &mut out[j * nrow..(j + 1) * nrow] {
                *v /= s;
            }
        }
    }
    let x = Mat::from_vec(nrow, x.ncol(), out).expect("same shape as the input");
    Scaled { x, center, scale }
}

/// `matrixStats::colSds(x, na.rm = na_rm)` with the default `refine = TRUE`, in double only.
///
/// A column with fewer than two usable values, or with a NaN when `na_rm` is unset, gives NA.
pub fn col_sds(x: MatRef<'_>, na_rm: bool) -> Vec<f64> {
    (0..x.ncol())
        .map(|j| {
            let col = x.col(j);
            if !na_rm && col.iter().any(|v| v.is_nan()) {
                return NA_REAL;
            }
            let values: Vec<f64> = col.iter().copied().filter(|v| !v.is_nan()).collect();
            let kk = values.len();
            if kk <= 1 {
                return NA_REAL;
            }
            let k = kk as f64;
            let mut sum = 0.0;
            for &v in &values {
                sum += v;
            }
            let mut mu = sum / k;
            sum = 0.0;
            for &v in &values {
                sum += v - mu;
            }
            mu += sum / k;
            let mut sigma2 = 0.0;
            for &v in &values {
                let d = v - mu;
                sigma2 += d * d;
            }
            (sigma2 / (kk - 1) as f64).sqrt()
        })
        .collect()
}
