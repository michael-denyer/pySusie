//! Brent's one-dimensional minimizer and R's wrappers over it.
//!
//! Derived from: R 4.5.2 `src/library/stats/src/optimize.c` (`Brent_fmin`, `fcn1`, `do_fmin`),
//! `src/library/stats/R/nlm.R` (`optimize`) and `src/library/stats/R/optim.R`
//! (`optim(method = "Brent")`).

use std::fmt;

use super::profile::{FusedSite, OracleProfile};

/// `Brent_fmin(ax, bx, f, tol)`: the minimizer of `f` on `[ax, bx]` to within `tol`, evaluating
/// `f` exactly where R's C code does and in the same order.
pub fn brent_fmin<P: OracleProfile>(
    ax: f64,
    bx: f64,
    tol: f64,
    mut f: impl FnMut(f64) -> f64,
) -> f64 {
    // c is the squared inverse of the golden ratio.
    let c = (3.0 - 5f64.sqrt()) * 0.5;
    let eps = f64::EPSILON.sqrt();

    let mut a = ax;
    let mut b = bx;
    let mut v = if P::fuses(FusedSite::BrentInit) {
        c.mul_add(b - a, a)
    } else {
        a + c * (b - a)
    };
    let mut w = v;
    let mut x = v;

    let mut d = 0.0f64;
    let mut e = 0.0f64;
    let mut fx = f(x);
    let mut fv = fx;
    let mut fw = fx;
    let tol3 = tol / 3.0;

    loop {
        let xm = (a + b) * 0.5;
        let tol1 = if P::fuses(FusedSite::BrentTol1) {
            eps.mul_add(x.abs(), tol3)
        } else {
            eps * x.abs() + tol3
        };
        let t2 = tol1 * 2.0;

        let limit = if P::fuses(FusedSite::BrentStop) {
            (-(b - a)).mul_add(0.5, t2)
        } else {
            t2 - (b - a) * 0.5
        };
        if (x - xm).abs() <= limit {
            break;
        }
        let mut p = 0.0f64;
        let mut q = 0.0f64;
        let mut r = 0.0f64;
        if e.abs() > tol1 {
            // Fit a parabola.
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = if P::fuses(FusedSite::BrentParabola) {
                (x - v).mul_add(q, -((x - w) * r))
            } else {
                (x - v) * q - (x - w) * r
            };
            q = (q - r) * 2.0;
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            r = e;
            e = d;
        }

        if p.abs() >= (q * 0.5 * r).abs() || p <= q * (a - x) || p >= q * (b - x) {
            // A golden-section step.
            e = if x < xm { b - x } else { a - x };
            d = c * e;
        } else {
            // A parabolic-interpolation step, kept away from the bounds.
            d = p / q;
            let u = x + d;
            if u - a < t2 || b - u < t2 {
                d = tol1;
                if x >= xm {
                    d = -d;
                }
            }
        }

        // f is never evaluated within tol1 of x.
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };

        let fu = f(u);

        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            v = w;
            w = x;
            x = u;
            fv = fw;
            fw = fx;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    x
}

/// An argument `do_fmin` or `optim` rejects, with R's error text as its `Display`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizeError {
    InvalidXmin,
    InvalidXmax,
    XminNotLessThanXmax,
    InvalidTol,
    /// `optim(method = "Brent")` with an infinite or NaN bound.
    BoundsNotFinite,
}

impl fmt::Display for OptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            OptimizeError::InvalidXmin => "invalid 'xmin' value",
            OptimizeError::InvalidXmax => "invalid 'xmax' value",
            OptimizeError::XminNotLessThanXmax => "'xmin' not less than 'xmax'",
            OptimizeError::InvalidTol => "invalid 'tol' value",
            OptimizeError::BoundsNotFinite => "'lower' and 'upper' must be finite values",
        })
    }
}

impl std::error::Error for OptimizeError {}

/// What `optimize` and `optim(method = "Brent")` return.
#[derive(Clone, Debug, PartialEq)]
pub struct Optimum {
    /// `minimum` (or `maximum`) from `optimize`, `par` from `optim`.
    pub argmin: f64,
    /// `objective` from `optimize`, `value` from `optim`: `f` evaluated once more at `argmin`.
    pub objective: f64,
    /// The warnings `fcn1` raised, in order.
    pub warnings: Vec<&'static str>,
}

/// `fcn1`: R replaces a non-finite objective value with `-DBL_MAX` or `DBL_MAX` and warns.
fn finite_or_warn(v: f64, warnings: &mut Vec<&'static str>) -> f64 {
    if v.is_finite() {
        v
    } else if v == f64::NEG_INFINITY {
        warnings.push("-Inf replaced by maximally negative value");
        -f64::MAX
    } else {
        warnings.push(if v.is_nan() {
            "NA/NaN replaced by maximum positive value"
        } else {
            "Inf replaced by maximum positive value"
        });
        f64::MAX
    }
}

/// `optimize(f, lower = lower, upper = upper, maximum = maximum, tol = tol)`.
pub fn optimize<P: OracleProfile>(
    mut f: impl FnMut(f64) -> f64,
    lower: f64,
    upper: f64,
    tol: f64,
    maximum: bool,
) -> Result<Optimum, OptimizeError> {
    if !lower.is_finite() {
        return Err(OptimizeError::InvalidXmin);
    }
    if !upper.is_finite() {
        return Err(OptimizeError::InvalidXmax);
    }
    if lower >= upper {
        return Err(OptimizeError::XminNotLessThanXmax);
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(OptimizeError::InvalidTol);
    }
    let mut warnings = Vec::new();
    let argmin = brent_fmin::<P>(lower, upper, tol, |x| {
        let v = if maximum { -f(x) } else { f(x) };
        finite_or_warn(v, &mut warnings)
    });
    let objective = f(argmin);
    Ok(Optimum {
        argmin,
        objective,
        warnings,
    })
}

/// `optim(par, f, method = "Brent", lower = lower, upper = upper, control = list(reltol =
/// reltol))` with the default `fnscale = 1`. R ignores `par` for this method.
pub fn optim_brent<P: OracleProfile>(
    mut f: impl FnMut(f64) -> f64,
    lower: f64,
    upper: f64,
    reltol: f64,
) -> Result<Optimum, OptimizeError> {
    const FNSCALE: f64 = 1.0;
    if !lower.is_finite() || !upper.is_finite() {
        return Err(OptimizeError::BoundsNotFinite);
    }
    let mut res = optimize::<P>(|p| f(p) / FNSCALE, lower, upper, reltol, false)?;
    res.objective *= FNSCALE;
    Ok(res)
}
