//! Multi-panel `ss_mixture_constructor`: panel correlation assembly, MAF/null filtering and
//! final `MixtureData` / `Params` construction.
//!
//! Derived from: susieR 4134b03 `R/susie_constructors.R` (`ss_mixture_constructor`).

use std::borrow::Cow;

use super::super::omega::{OmegaCache, effective_b, form_x_meta, weighted_sum};
use super::methods::{MixtureData, pad_square, standardized, subset_square};
use crate::data::finite_reference::{FinitePanel, r_finite_diagnostics};
use crate::data::messages::{self, Error, Message, na_condition, stop, unsupported};
use crate::data::params::{Convergence, Params, ParamsInput, RMismatch, RssOptions, RssParams};
use crate::data::rss::{Panels, Prelude};
use crate::data::ss::{is_symmetric, maf_keep, maf_keeps_too_few};
use crate::data::weights::{normalize_null_weight, normalize_prior_weights};
use crate::data::{
    ColMeans, Dimnames, Matrix, Predictor, RNum, RssData, SampleSize, SsData, Storage, Vector,
};
use crate::post::purity::safe_cov2cor;
use crate::rmath::blas;
use crate::rmath::cov2cor::{NON_POSITIVE_DIAGONAL, cov2cor};
use crate::rmath::lapack::eigen_symmetric;
use crate::rmath::mat::Mat;
use crate::rmath::matprod::{Operand, crossprod};
use crate::rmath::ops::symmetrize;
use crate::rmath::profile::OracleProfile;
use crate::rmath::qnorm::qnorm5;

struct PanelCorrelations {
    panel_r: Vec<Mat>,
    x_list: Option<Vec<Mat>>,
    cache: Option<OmegaCache>,
    dimnames: Option<Dimnames>,
}

/// Convert the raw `R` or `X` panel list into correlation matrices, standardized factor matrices
/// (if `X`), reduced-basis cache (if total rows < p), and inherited `dimnames`.
fn build_panel_correlations<P: OracleProfile>(
    panels: &Panels<'_>,
    z_data: &[f64],
    p: usize,
    log: &mut Vec<Message>,
) -> Result<PanelCorrelations, Error> {
    let k = panels.matrices().len();
    let mut panel_r: Vec<Mat> = Vec::with_capacity(k);
    let mut x_list: Option<Vec<Mat>> = None;
    let mut cache = None;
    // R_init takes the names of the first panel that has them, as `+` keeps the names of its
    // first named operand, and through XtX they name the variables of an R list. The factor
    // matrix of an X list has no names, but diag(R_init) does.
    let dimnames: Option<Dimnames>;
    match panels {
        Panels::R(list) => {
            // Every panel is checked before any is converted.
            if list.iter().any(|r| r.nrow() != p || r.ncol() != p) {
                return Err(stop(
                    "Each element of R list must have dimension length(z) by length(z).",
                ));
            }
            for r in list {
                let m = Mat::from_vec(p, p, r.data().to_vec()).expect("p by p");
                let m = if is_symmetric(r) == Some(true) {
                    m
                } else {
                    symmetrize(m.as_ref())
                };
                panel_r.push(safe_cov2cor(m.as_ref(), log));
            }
            // safe_cov2cor transposes the names of its argument.
            dimnames = list
                .iter()
                .find_map(|r| r.dimnames.as_ref())
                .map(Dimnames::transposed);
        }
        Panels::X(list) => {
            if list.iter().any(|x| x.ncol() != p) {
                return Err(stop("Each element of X list must have length(z) columns."));
            }
            // crossprod(Xk) is named by the columns of Xk on both sides.
            dimnames = list.iter().find_map(Matrix::colnames).map(|cols| Dimnames {
                rows: Some(cols.clone()),
                cols: Some(cols.clone()),
            });
            let mut std = Vec::with_capacity(k);
            for x in list {
                let s = standardized::<P>(x);
                let t = blas::threads_for(s.nrow() * p, blas::max_threads());
                let xtx =
                    crossprod::<P>(Operand::Matrix(s.as_ref()), Operand::Matrix(s.as_ref()), t)
                        .expect("conformable");
                let (r, warned) = cov2cor(xtx.as_ref()).map_err(stop)?;
                if warned {
                    log.push(Message::r_warning(NON_POSITIVE_DIAGONAL));
                }
                panel_r.push(r);
                std.push(s);
            }
            // lint-allow(iter-reductions): an integer count of rows.
            let rows: usize = std.iter().map(Mat::nrow).sum();
            if rows < p {
                cache = Some(OmegaCache::new::<P>(&std, z_data)?);
            }
            x_list = Some(std);
        }
    }
    Ok(PanelCorrelations {
        panel_r,
        x_list,
        cache,
        dimnames,
    })
}

struct FilteredPanels {
    panel_r: Vec<Mat>,
    x_list: Option<Vec<Mat>>,
    cache: Option<OmegaCache>,
    dimnames: Option<Dimnames>,
    z_data: Vec<f64>,
    z_names: Option<Vec<String>>,
    z_strings: bool,
    null_weight: Option<f64>,
    prior_weights: Vector<'static>,
    p: usize,
    p_r: RNum,
}

/// Apply MAF filtering, check `z` for inf/NA values, normalize `null_weight` / `prior_weights`,
/// and pad the null variable column when `null_weight > 0`.
fn filter_and_pad_panels<P: OracleProfile>(
    built: PanelCorrelations,
    z: Vector<'_>,
    prelude: &Prelude<'_>,
    opts: &RssOptions,
    log: &mut Vec<Message>,
) -> Result<FilteredPanels, Error> {
    let c = &opts.common;
    let PanelCorrelations {
        mut panel_r,
        mut x_list,
        cache,
        mut dimnames,
    } = built;
    let mut z_data = z.data.into_owned();
    let mut z_names = z.names;
    let mut prior_weights = c.prior_weights.clone();
    let mut p = z_data.len();

    if let Some(maf) = &opts.maf {
        if maf.len() != p {
            return Err(stop(format!(
                "The length of maf does not agree with expected {p}."
            )));
        }
        let id = maf_keep(maf, opts.maf_thresh);
        if id.len() < 2 {
            return Err(maf_keeps_too_few(id.len()));
        }
        z_data = id.iter().map(|&i| z_data[i]).collect();
        z_names = z_names.map(|names| id.iter().map(|&i| names[i].clone()).collect());
        panel_r = panel_r.iter().map(|r| subset_square(r, &id)).collect();
        x_list = x_list.map(|list| list.iter().map(|x| x.columns(&id)).collect());
        let pick = |names: Vec<String>| id.iter().map(|&i| names[i].clone()).collect();
        dimnames = dimnames.map(|d| Dimnames {
            rows: d.rows.map(pick),
            cols: d.cols.map(pick),
        });
        prior_weights = crate::data::ss::subset_prior_weights(prior_weights.as_ref(), &id)?;
        p = id.len();
    }
    if z_data.iter().any(|v| v.is_infinite()) {
        return Err(stop("z contains infinite values."));
    }
    // A z of strings is NaN here, which R's `anyNA()` does not see.
    let z_strings = prelude
        .z_user
        .as_ref()
        .is_some_and(|z| z.storage == Storage::Other);
    if !z_strings && z_data.iter().any(|v| v.is_nan()) {
        log.push(messages::na_replaced_warning("z-scores"));
        for v in &mut z_data {
            if v.is_nan() {
                *v = 0.0;
            }
        }
    }

    let nw = normalize_null_weight(c.null_weight, prior_weights, p)?;
    let mut p_r = RNum::from_count(p)?;
    if nw.add_null() {
        panel_r = panel_r.iter().map(pad_square).collect();
        if let Some(list) = &mut x_list {
            for x in list.iter_mut() {
                let mut data = x.data().to_vec();
                data.resize(x.nrow() * (x.ncol() + 1), 0.0);
                *x = Mat::from_vec(x.nrow(), x.ncol() + 1, data).expect("one more column");
            }
        }
        z_data.push(0.0);
        z_names = z_names.map(|mut names| {
            names.push(String::new());
            names
        });
        dimnames = crate::data::robj::pad_both_dimnames(dimnames.as_ref());
        // p <- p + 1L keeps p an integer, as null_index then is.
        p += 1;
        p_r = RNum::from_count(p)?;
    }
    let prior_weights = normalize_prior_weights::<P>(nw.prior_weights.clone(), p)?;
    Ok(FilteredPanels {
        panel_r,
        x_list,
        cache,
        dimnames,
        z_data,
        z_names,
        z_strings,
        null_weight: nw.null_weight,
        prior_weights,
        p,
        p_r,
    })
}

/// Form `R_init`, `R_finite` diagnostics, the initial predictor, `Params`, and `MixtureData`.
#[allow(clippy::too_many_arguments)]
fn assemble_mixture_data<P: OracleProfile>(
    filtered: FilteredPanels,
    n: RNum,
    eb_mix_z_ref: f64,
    b_list: Option<Vec<f64>>,
    init_panel: Option<usize>,
    prelude: &Prelude<'_>,
    opts: &RssOptions,
    log: &mut Vec<Message>,
) -> Result<(MixtureData, Params), Error> {
    let c = &opts.common;
    let control = &opts.control;
    let FilteredPanels {
        panel_r,
        x_list,
        cache,
        dimnames,
        z_data,
        z_names,
        z_strings,
        null_weight,
        prior_weights,
        p,
        p_r,
    } = filtered;

    let k = panel_r.len();
    let k_best = init_panel.unwrap_or(0);
    let mut omega_init = vec![0.0; k];
    omega_init[k_best] = 1.0;
    let r_init = symmetrize(weighted_sum(&omega_init, &panel_r).as_ref());

    let r_finite_b = match (&b_list, opts.r_mismatch) {
        (Some(b), _) => Some(effective_b::<P>(&omega_init, b)),
        (None, RMismatch::None) => None,
        (None, _) => Some(f64::INFINITY),
    };
    let threads = blas::threads_for(p * p, blas::max_threads());
    let diagnostics = r_finite_b.map(|b| {
        let names = dimnames.as_ref().and_then(Dimnames::diag_names);
        (
            r_finite_diagnostics::<P>(FinitePanel::R(r_init.as_ref()), b, p, threads),
            names,
        )
    });

    let nm1 = n.value() - 1.0;
    let root = nm1.sqrt();
    let (predictor, has_scale) = match &x_list {
        None => {
            let xtx: Vec<f64> = r_init.data().iter().map(|v| nm1 * v).collect();
            (
                Predictor::XtX(Matrix::new(p, p, xtx, dimnames.clone()).expect("p by p")),
                false,
            )
        }
        // form_X_meta fills an unnamed matrix.
        Some(list) => {
            let meta = form_x_meta(list, &omega_init);
            let x: Vec<f64> = meta.data().iter().map(|v| v * root).collect();
            (
                Predictor::X(Matrix::new(meta.nrow(), p, x, None).expect("rows by p")),
                true,
            )
        }
    };
    let eigen_r = if opts.r_mismatch == RMismatch::None {
        None
    } else {
        Some(eigen_symmetric(r_init.as_ref()).map_err(stop)?)
    };

    // force_pip: the weight updates break the ELBO's monotonicity.
    let convergence_method = if c.convergence_method == Convergence::Elbo {
        Convergence::Pip
    } else {
        c.convergence_method
    };
    let params = Params::new(
        prelude.supported.clone(),
        c,
        ParamsInput {
            null_weight,
            max_iter: Some(prelude.max_iter),
            check_prior: Some(control.check_prior),
            model_init: prelude.model_init.clone(),
            convergence_method,
            rss: Some(RssParams {
                r_mismatch: opts.r_mismatch,
                r_mismatch_method: control.mismatch_estimator,
                eb_mix_ref: control.mixture_reference_p,
                eb_mix_z_ref,
                eig_delta_rel: control.qc_eigen_tol_rel,
                eig_delta_abs: control.qc_eigen_tol_abs,
                artifact_threshold: control.artifact_threshold,
                r_sensitivity_threshold: control.sensitivity_threshold,
            }),
            ..ParamsInput::from_common(c, prelude.l, n, prior_weights)
        },
        log,
    )?;

    // `Xty = sqrt(nm1) * z` is where susieR fails on a z of strings.
    if z_strings {
        return Err(unsupported(messages::Z_STRINGS_PANELS));
    }
    let xty = Vector {
        data: Cow::Owned(z_data.iter().map(|v| root * v).collect()),
        names: z_names.clone(),
    };
    let weights = vec![nm1; p];
    let ss = SsData {
        predictor,
        d: Vector::new(weights.clone()),
        scale: Vector::new(vec![1.0; p]),
        xty,
        yty: nm1,
        n,
        p: p_r,
        x_colmeans: ColMeans::Values(Vector::new(vec![0.0; p])),
        y_mean: Some(0.0),
    };
    let rss = RssData {
        ss,
        eb_mix_ref: control.mixture_reference_p,
        eb_mix_z_ref,
        z_marginal: Vector {
            data: Cow::Owned(z_data.clone()),
            names: z_names,
        },
        r_finite_b,
        r_finite_b_is_integer: false,
        r_finite_diagnostics: diagnostics,
        r_mismatch: opts.r_mismatch,
        eigen_r,
    };
    Ok((
        MixtureData {
            rss,
            panel_r,
            omega_init,
            b_list,
            cache,
            z: z_data,
            nm1,
            weights,
            has_scale,
        },
        params,
    ))
}

/// `ss_mixture_constructor`, from the PVE-adjusted z-scores, the panels as the multi-panel
/// branch passes them (the factor matrices centered), the reference sizes and the panel the
/// single-panel fits chose.
pub(super) fn ss_mixture_constructor<P: OracleProfile>(
    prelude: &Prelude<'_>,
    panels: &Panels<'_>,
    b_list: Option<Vec<f64>>,
    init_panel: Option<usize>,
    opts: &RssOptions,
    log: &mut Vec<Message>,
) -> Result<(MixtureData, Params), Error> {
    // `!is.numeric(n)` stops on a logical, as on any other value that is not a number.
    let n = match prelude.n.as_ref().and_then(SampleSize::number) {
        Some(n) if n.value().is_nan() => return Err(na_condition()),
        Some(n) if n.value() > 1.0 => n,
        _ => return Err(stop("Sample size 'n' is required for multi-panel mode.")),
    };
    let eb_mix_z_ref = qnorm5::<P>(
        opts.control.mixture_reference_p / 2.0,
        0.0,
        1.0,
        false,
        false,
    );
    let z = prelude
        .z
        .clone()
        .ok_or_else(|| stop("Multi-panel mode requires z-scores."))?;
    if panels.matrices().is_empty() {
        return Err(stop("Multi-panel input must contain at least one panel."));
    }
    let built = build_panel_correlations::<P>(panels, &z.data, z.len(), log)?;
    let filtered = filter_and_pad_panels::<P>(built, z, prelude, opts, log)?;
    assemble_mixture_data::<P>(
        filtered,
        n,
        eb_mix_z_ref,
        b_list,
        init_panel,
        prelude,
        opts,
        log,
    )
}
