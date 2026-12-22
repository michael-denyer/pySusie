//! The fields of susieR's `susie` object for a fit: each field's name and value, as R stores it,
//! in R's order. A parity comparison checks the names of R's lists in order, and R adds each
//! field where the fit first assigns it, so which fields a fit has, and their order, depend on
//! which parts it has. The Rust golden writer is a loop over these fields, and the fit
//! dictionary carries their names and kinds to the Python parity writer. The fields `R_mismatch`
//! leaves on the fit and those of `R_finite_diagnostics` have walks of their own, which the
//! golden writer and the fit dictionary both follow.
//!
//! Original work: the assignment points recorded against susieR 4134b03 by the corpus, from
//! `initialize_susie_model`, `initialize_ser_model`, `ibss_initialize`, the first effect and
//! weight updates, `ibss_finalize`, `susie_ser` and `susie_rss`'s list-of-panels path.

use super::ash::AshFit;
use super::finalize::{FittedField, MixtureFit, NigFit, PanelFit, SerFit, SusieFit, UnmappableFit};
use super::inf::InfFit;
use super::mismatch::{LambdaEstimate, MismatchFit, MismatchInit, Region, SerModel};
use super::slot::{SlotFit, SlotPosterior};
use super::track::Track;
use crate::data::{RNum, Vector};
use crate::post::CredibleSets;
use crate::rmath::mat::Mat;

/// R's `NA_integer_`, the smallest `i32`.
const NA_INTEGER: i32 = i32::MIN;

/// One field of R's `susie` object.
#[derive(Clone, Copy)]
pub struct RField<'a> {
    pub name: &'static str,
    pub value: RValue<'a>,
}

/// A field's value, as R stores it.
#[derive(Clone, Copy)]
pub enum RValue<'a> {
    /// A double vector.
    Doubles(&'a [f64]),
    /// A double that R stores as a vector of one.
    Double(f64),
    /// A double matrix without dimnames.
    Matrix(&'a Mat),
    /// A double matrix whose dimnames are `list(NULL, variable names)` when the fit has them.
    VariableMatrix(&'a Mat),
    /// A double vector R stores as a p by 1 matrix.
    Column(&'a [f64]),
    /// A double vector with its names, if it has any.
    Named(&'a [f64], Option<&'a [String]>),
    /// A number R stores as an integer or as a double.
    Number(RNum),
    Integer(i32),
    Logical(bool),
    String(&'a str),
    /// R's `NULL`, kept as a named entry of the list (e.g. `susie_ser`'s `null_weight = NULL`).
    Null,
    /// A list with a layout of its own.
    Part(Part<'a>),
}

/// The lists among a fit's fields, each written by code of its own.
#[derive(Clone, Copy)]
pub enum Part<'a> {
    /// `lbf_grid`: one matrix per prior variance on the grid.
    LbfGrid(&'a [Mat]),
    Sets(&'a CredibleSets),
    Trace(&'a Track),
    /// `R_finite_diagnostics`.
    Diagnostics(&'a MismatchFit),
    /// `R_mismatch_init`.
    MismatchInit(&'a MismatchFit),
    /// `R_mismatch_trace`.
    MismatchTrace(&'a MismatchFit),
    /// The `ser_model` of `R_finite_diagnostics`.
    SerModel(&'a SerModel),
    /// The `bf_attenuation` of `R_finite_diagnostics`.
    BfAttenuation(&'a MismatchFit),
    /// `single_panel_fits`, with `None` for a panel whose fit stopped.
    SinglePanelFits(&'a [Option<SusieFit>]),
}

/// How R stores a field: the encoder the Python writer picks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Double,
    Matrix,
    VariableMatrix,
    Column,
    Named,
    Integer,
    Logical,
    String,
    Null,
    LbfGrid,
    Sets,
    Trace,
    Diagnostics,
    MismatchInit,
    MismatchTrace,
    SerModel,
    BfAttenuation,
    SinglePanelFits,
}

impl Kind {
    /// Every kind, in the order declared. The Python writer has an encoder for each.
    pub const ALL: [Kind; 18] = [
        Kind::Double,
        Kind::Matrix,
        Kind::VariableMatrix,
        Kind::Column,
        Kind::Named,
        Kind::Integer,
        Kind::Logical,
        Kind::String,
        Kind::Null,
        Kind::LbfGrid,
        Kind::Sets,
        Kind::Trace,
        Kind::Diagnostics,
        Kind::MismatchInit,
        Kind::MismatchTrace,
        Kind::SerModel,
        Kind::BfAttenuation,
        Kind::SinglePanelFits,
    ];

    /// The kind's name in the fit dictionary: its R storage, or a list's field name.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Double => "double",
            Kind::Matrix => "matrix",
            Kind::VariableMatrix => "variable_matrix",
            Kind::Column => "column",
            Kind::Named => "named",
            Kind::Integer => "integer",
            Kind::Logical => "logical",
            Kind::String => "string",
            Kind::Null => "null",
            Kind::LbfGrid => "lbf_grid",
            Kind::Sets => "sets",
            Kind::Trace => "trace",
            Kind::Diagnostics => "R_finite_diagnostics",
            Kind::MismatchInit => "R_mismatch_init",
            Kind::MismatchTrace => "R_mismatch_trace",
            Kind::SerModel => "ser_model",
            Kind::BfAttenuation => "bf_attenuation",
            Kind::SinglePanelFits => "single_panel_fits",
        }
    }
}

impl RValue<'_> {
    pub fn kind(&self) -> Kind {
        match self {
            RValue::Doubles(_) | RValue::Double(_) | RValue::Number(RNum::Dbl(_)) => Kind::Double,
            RValue::Matrix(_) => Kind::Matrix,
            RValue::VariableMatrix(_) => Kind::VariableMatrix,
            RValue::Column(_) => Kind::Column,
            RValue::Named(..) => Kind::Named,
            RValue::Number(RNum::Int(_)) | RValue::Integer(_) => Kind::Integer,
            RValue::Logical(_) => Kind::Logical,
            RValue::String(_) => Kind::String,
            RValue::Null => Kind::Null,
            RValue::Part(part) => match part {
                Part::LbfGrid(_) => Kind::LbfGrid,
                Part::Sets(_) => Kind::Sets,
                Part::Trace(_) => Kind::Trace,
                Part::Diagnostics(_) => Kind::Diagnostics,
                Part::MismatchInit(_) => Kind::MismatchInit,
                Part::MismatchTrace(_) => Kind::MismatchTrace,
                Part::SerModel(_) => Kind::SerModel,
                Part::BfAttenuation(_) => Kind::BfAttenuation,
                Part::SinglePanelFits(_) => Kind::SinglePanelFits,
            },
        }
    }
}

fn field<'a>(name: &'static str, value: RValue<'a>) -> RField<'a> {
    RField { name, value }
}

fn double(x: &f64) -> RValue<'_> {
    RValue::Double(*x)
}

fn named<'a>(v: &'a Vector<'static>) -> RValue<'a> {
    RValue::Named(&v.data, v.names.as_deref())
}

impl SusieFit {
    /// The fields of R's `susie` object for this fit, in R's order.
    pub fn r_fields(&self) -> Vec<RField<'_>> {
        use RValue::{Column, Doubles, Logical, Number, VariableMatrix};
        // Every field by name, here and in each part whose fields the walk lays out, so a field
        // the core adds to one of them fails to compile until the walk lays it out or names it
        // `_`. `z_is_column` and `variable_names` say how R stores other fields.
        let SusieFit {
            alpha: _,
            mu: _,
            mu2: _,
            v: _,
            kl: _,
            lbf: _,
            lbf_variable: _,
            sigma2: _,
            pi: _,
            null_index: _,
            fitted_field: _,
            converged: _,
            lbf_grid: _,
            slot: _,
            convergence_reason: _,
            elbo: _,
            niter: _,
            x_column_scale_factors: _,
            intercept: _,
            fitted: _,
            sets: _,
            pip: _,
            z: _,
            z_is_column: _,
            variable_names: _,
            trace: _,
            mismatch: _,
            nig: _,
            unmappable: _,
            mixture: _,
            panels: _,
            ser: _,
        } = self;
        if let Some(ser) = &self.ser {
            return self.ser_fields(ser);
        }
        let mut fields = vec![
            field("alpha", VariableMatrix(&self.alpha)),
            field("mu", VariableMatrix(&self.mu)),
            field("mu2", VariableMatrix(&self.mu2)),
            field("V", Doubles(&self.v)),
            field("KL", Doubles(&self.kl)),
            field("lbf", Doubles(&self.lbf)),
            field("lbf_variable", VariableMatrix(&self.lbf_variable)),
            field("sigma2", double(&self.sigma2)),
            field("pi", named(&self.pi)),
        ];
        // initialize_susie_model.ss starts no `rv` on the ash path, so the first NIG update adds
        // it after `yy_residual`.
        let rv_at_update = self.unmappable.ash().is_some();
        if let Some(nig) = &self.nig
            && !rv_at_update
        {
            fields.push(field("rv", Doubles(&nig.rv)));
        }
        self.push_unmappable_fields(&mut fields);
        fields.push(field("null_index", Number(self.null_index)));
        match &self.fitted_field {
            FittedField::Xr(v) => fields.push(field("Xr", Doubles(v))),
            FittedField::XtXr(v) => fields.push(field("XtXr", Doubles(v))),
            FittedField::None => {}
        }
        fields.push(field("converged", Logical(self.converged)));
        self.push_post_converged_fields(&mut fields, rv_at_update);
        // Only `susie_workhorse` sets `model$elbo`, with one value per iteration, so a fit from
        // `ibss_finalize` after `ibss_initialize`, whose objective history is empty, has none.
        if !self.elbo.is_empty() {
            fields.push(field("elbo", Doubles(&self.elbo)));
        }
        fields.push(field(
            "niter",
            RValue::Integer(self.niter.unwrap_or(NA_INTEGER)),
        ));
        if let Some(scale) = &self.x_column_scale_factors {
            fields.push(field("X_column_scale_factors", named(scale)));
        }
        fields.push(field("intercept", double(&self.intercept)));
        if let Some(fitted) = &self.fitted {
            fields.push(field("fitted", named(fitted)));
        }
        if let Some(sets) = &self.sets {
            fields.push(field("sets", RValue::Part(Part::Sets(sets))));
        }
        fields.push(field("pip", named(&self.pip)));
        if let Some(z) = &self.z {
            let z = if self.z_is_column {
                Column(&z.data)
            } else {
                Doubles(&z.data)
            };
            fields.push(field("z", z));
        }
        if let Some(m) = &self.mismatch {
            fields.push(field(
                "R_finite_diagnostics",
                RValue::Part(Part::Diagnostics(m)),
            ));
        }
        if let Some(track) = &self.trace {
            fields.push(field("trace", RValue::Part(Part::Trace(track))));
        }
        self.push_tail_fields(&mut fields);
        fields
    }

    fn ser_fields<'a>(&'a self, ser: &'a SerFit) -> Vec<RField<'a>> {
        use RValue::{Doubles, Logical, Number, VariableMatrix};
        let SerFit {
            null_weight,
            pve_adjustment,
        } = ser;
        let mut fields = vec![
            field("alpha", VariableMatrix(&self.alpha)),
            field("mu", VariableMatrix(&self.mu)),
            field("mu2", VariableMatrix(&self.mu2)),
            field("V", Doubles(&self.v)),
            field("KL", Doubles(&self.kl)),
            field("lbf", Doubles(&self.lbf)),
            field("lbf_variable", VariableMatrix(&self.lbf_variable)),
            field("sigma2", double(&self.sigma2)),
            field("pi", named(&self.pi)),
            field(
                "null_weight",
                match null_weight {
                    Some(w) => double(w),
                    None => RValue::Null,
                },
            ),
            field("elbo", Doubles(&self.elbo)),
            field("niter", RValue::Integer(self.niter.unwrap_or(NA_INTEGER))),
            field("converged", Logical(self.converged)),
        ];
        if let Some(scale) = &self.x_column_scale_factors {
            fields.push(field("X_column_scale_factors", named(scale)));
        }
        fields.push(field("intercept", double(&self.intercept)));
        if let Some(z) = &self.z {
            fields.push(field("z", named(z)));
        }
        if let Some(pve) = pve_adjustment {
            fields.push(field("pve_adjustment", named(pve)));
        }
        fields.push(field("null_index", Number(self.null_index)));
        fields.push(field("pip", named(&self.pip)));
        if let Some(sets) = &self.sets {
            fields.push(field("sets", RValue::Part(Part::Sets(sets))));
        }
        fields
    }

    fn push_unmappable_fields<'a>(&'a self, fields: &mut Vec<RField<'a>>) {
        use RValue::{Column, Doubles};
        match &self.unmappable {
            UnmappableFit::Inf(InfFit {
                omega_var,
                xt_omega_y,
                tau2,
                theta,
                theta_is_column,
            }) => {
                if let Some(omega_var) = omega_var {
                    fields.push(field("omega_var", Doubles(omega_var)));
                }
                if let Some(xt_omega_y) = xt_omega_y {
                    fields.push(field("XtOmegay", Doubles(xt_omega_y)));
                }
                let theta = if *theta_is_column {
                    Column(theta)
                } else {
                    Doubles(theta)
                };
                fields.extend([field("tau2", double(tau2)), field("theta", theta)]);
            }
            // `ash_pi` comes later, around `convergence_reason`.
            UnmappableFit::Ash(AshFit {
                tau2,
                theta,
                pi: _,
                pi_before_reason: _,
            }) => {
                fields.extend([field("tau2", double(tau2)), field("theta", Doubles(theta))]);
            }
            UnmappableFit::None => {}
        }
    }

    fn push_post_converged_fields<'a>(&'a self, fields: &mut Vec<RField<'a>>, rv_at_update: bool) {
        use RValue::{Doubles, Logical, Matrix, Number};
        // ibss_initialize adds the slot weights, before anything a fit adds later.
        if let Some(slot) = &self.slot {
            fields.push(field("slot_weights", Doubles(&slot.weights)));
        }
        // The weight update of a mixture sets `R_finite_B`: in place when `R_mismatch` started
        // the model with it, and after `omega` otherwise.
        let mut weight_update_b = self
            .mixture
            .as_ref()
            .and_then(|m| m.r_finite_b)
            .map(RNum::Dbl);
        if let Some(m) = &self.mismatch {
            push_mismatch_start_fields(fields, m, &mut weight_update_b);
        }
        // The first effect update adds its fields after the ones `R_mismatch` starts the model
        // with. `compute_R_mismatch_state` runs after it, in a cold start's one-effect
        // initialization or at the end of the first sweep.
        if let Some(NigFit { rv, yy_residual }) = &self.nig {
            if let Some(yy) = yy_residual {
                fields.push(field("yy_residual", double(yy)));
            }
            if rv_at_update {
                fields.push(field("rv", Doubles(rv)));
            }
        }
        if let Some(grids) = &self.lbf_grid {
            fields.push(field("lbf_grid", RValue::Part(Part::LbfGrid(grids))));
        }
        // update_fitted_values.ss_mixture adds the z-scale summaries in the first effect update,
        // and the first weight update adds the rest, below.
        if let Some(MixtureFit {
            z,
            zbar,
            diag_postb2,
            omega: _,
            r_finite_b: _,
            omega_converged: _,
        }) = &self.mixture
        {
            fields.extend([
                field("Z", Matrix(z)),
                field("zbar", Doubles(zbar)),
                field("diag_postb2", Doubles(diag_postb2)),
            ]);
        }
        if let Some(m) = &self.mismatch {
            push_mismatch_state_fields(fields, m);
        }
        if let Some(m) = &self.mixture {
            if let Some(omega) = &m.omega {
                fields.push(field("omega", Doubles(omega)));
            }
            if let Some(b) = weight_update_b {
                fields.push(field("R_finite_B", Number(b)));
            }
            if m.omega_converged {
                fields.push(field("omega_converged", Logical(true)));
            }
        }
        // SuSiE-ash's first update after a sweep adds `ash_pi`. A joint panel fit without
        // `estimate_residual_variance` has no such update, and its final pass adds it after
        // `convergence_reason`.
        let ash_pi = self
            .unmappable
            .ash()
            .and_then(|ash| ash.pi.as_deref())
            .map(|pi| field("ash_pi", Doubles(pi)));
        let ash_pi_before_reason = self
            .unmappable
            .ash()
            .is_some_and(|ash| ash.pi_before_reason);
        if ash_pi_before_reason {
            fields.extend(ash_pi);
        }
        if let Some(reason) = &self.convergence_reason {
            fields.push(field("convergence_reason", RValue::String(reason)));
        }
        if !ash_pi_before_reason {
            fields.extend(ash_pi);
        }
    }

    fn push_tail_fields<'a>(&'a self, fields: &mut Vec<RField<'a>>) {
        use RValue::Doubles;
        // A fit has the mixture's omega_weights or the panels', never both: a fit to a list of one
        // panel keeps no panel weights, and the fit to two or more is a refit without a mixture.
        let mixture_weights = self.mixture.as_ref().and_then(|m| m.omega.as_ref());
        let panel_weights = self.panels.as_ref().and_then(|p| p.omega_weights.as_ref());
        debug_assert!(
            mixture_weights.is_none() || panel_weights.is_none(),
            "a fit holds both the mixture's and the panels' omega_weights"
        );
        if let Some(omega) = mixture_weights {
            fields.push(field("omega_weights", Doubles(omega)));
        }
        // ibss_finalize ends with the slot activities under the names a caller reads.
        if let Some(SlotFit {
            weights,
            c_hat_total,
            posterior,
        }) = &self.slot
        {
            fields.extend([
                field("c_hat", Doubles(weights)),
                field("C_hat", double(c_hat_total)),
            ]);
            fields.extend(match posterior {
                SlotPosterior::BetaBinom { a_beta, b_beta } => [
                    field("a_beta", double(a_beta)),
                    field("b_beta", double(b_beta)),
                ],
                SlotPosterior::Poisson { a_g, b_g } => {
                    [field("a_g", double(a_g)), field("b_g", double(b_g))]
                }
            });
        }
        // susie_rss ends a fit to a list of panels with the weights and the single-panel fits.
        if let Some(PanelFit {
            omega_weights,
            single_panel_fits,
        }) = &self.panels
        {
            if let Some(omega) = omega_weights {
                fields.push(field("omega_weights", Doubles(omega)));
            }
            fields.push(field(
                "single_panel_fits",
                RValue::Part(Part::SinglePanelFits(single_panel_fits)),
            ));
        }
    }
}

/// The fields `ibss_initialize` starts a fit with `R_mismatch` with: `lambda_bias`,
/// `B_corrected` and `R_finite_B`, then on a warm start the carried `R_mismatch_init`. The
/// start's `R_finite_B` takes the value out of `weight_update_b` when a weight update set one.
fn push_mismatch_start_fields<'a>(
    fields: &mut Vec<RField<'a>>,
    m: &'a MismatchFit,
    weight_update_b: &mut Option<RNum>,
) {
    // `push_mismatch_state_fields` lays out the region, the trace and a cold start's record. The
    // writers of the nested lists read the rest, and so does a warm start.
    let MismatchFit {
        mode: _,
        b,
        lambda,
        region: _,
        init,
        trace: _,
        base: _,
        base_names: _,
        per_variable_penalty: _,
        ser_model: _,
        bf_attenuation: _,
        set_names: _,
        r_reliability_flag: _,
        ser_fallback: _,
    } = m;
    if let Some(LambdaEstimate {
        lambda_bias,
        b_corrected,
    }) = lambda
    {
        let b = weight_update_b.take().unwrap_or(*b);
        fields.extend([
            field("lambda_bias", double(lambda_bias)),
            field("B_corrected", double(b_corrected)),
            field("R_finite_B", RValue::Number(b)),
        ]);
    }
    if let Some(MismatchInit { carried: true, .. }) = init {
        // ibss_initialize restores a carried record where it starts `lambda_bias`, and the port
        // has both only with `R_mismatch`.
        debug_assert!(lambda.is_some(), "a carried R_mismatch_init without lambda");
        fields.push(mismatch_init_field(m));
    }
}

/// The fields of a fit with `R_mismatch` that follow the first effect update:
/// `compute_R_mismatch_state`'s, `R_mismatch_trace`, and the `R_mismatch_init` of a cold start.
fn push_mismatch_state_fields<'a>(fields: &mut Vec<RField<'a>>, m: &'a MismatchFit) {
    use RValue::Logical;
    let MismatchFit {
        region,
        init,
        trace,
        ..
    } = m;
    // compute_R_mismatch_state's order.
    if let Some(
        r @ Region {
            method,
            q_art,
            artifact_evaluable,
            artifact_flag,
            low_eigen_count,
            low_eigen_fraction,
            eig_delta,
        },
    ) = region
    {
        fields.extend([
            field("R_mismatch_method", RValue::String(method.r_str())),
            field("Q_art", double(q_art)),
            field("artifact_evaluable", Logical(*artifact_evaluable)),
            field("artifact_flag", Logical(*artifact_flag)),
            field("low_eigen_count", RValue::Integer(*low_eigen_count as i32)),
            field("low_eigen_fraction", double(low_eigen_fraction)),
            field("eig_delta", double(eig_delta)),
            field("mode_label", RValue::String(r.mode_label())),
        ]);
    }
    if trace.is_some() {
        fields.push(field(
            "R_mismatch_trace",
            RValue::Part(Part::MismatchTrace(m)),
        ));
    }
    if let Some(MismatchInit { carried: false, .. }) = init {
        fields.push(mismatch_init_field(m));
    }
}

fn mismatch_init_field(m: &MismatchFit) -> RField<'_> {
    field("R_mismatch_init", RValue::Part(Part::MismatchInit(m)))
}

impl MismatchFit {
    /// The fields `R_mismatch` leaves on susieR's fit itself, in R's order, with the
    /// `R_finite_B` the fit started with.
    pub fn fit_fields(&self) -> Vec<RField<'_>> {
        let mut fields = Vec::new();
        push_mismatch_start_fields(&mut fields, self, &mut None);
        push_mismatch_state_fields(&mut fields, self);
        fields
    }

    /// `fit$R_finite_diagnostics`, in the order `ibss_finalize` and `susie_rss` build it.
    pub fn diagnostics_fields(&self) -> Vec<RField<'_>> {
        use RValue::{Logical, Part as P, String};
        let MismatchFit {
            mode,
            b,
            lambda,
            region,
            init,
            trace,
            base,
            base_names,
            per_variable_penalty,
            ser_model,
            bf_attenuation,
            set_names: _,
            r_reliability_flag,
            ser_fallback,
        } = self;
        let mut fields = vec![
            field("B", RValue::Number(*b)),
            field("p", RValue::Integer(base.p as i32)),
            field("R_frob_sq_debiased", double(&base.r_frob_sq_debiased)),
            field("effective_rank", double(&base.effective_rank)),
            field("r_over_B", double(&base.r_over_b)),
            field(
                "Rhat_diag_deviation",
                RValue::Named(&base.rhat_diag_deviation, base_names.as_deref()),
            ),
        ];
        if let Some(LambdaEstimate {
            lambda_bias,
            b_corrected,
        }) = lambda
        {
            fields.extend([
                field("lambda_bias", double(lambda_bias)),
                field("B_corrected", double(b_corrected)),
            ]);
        }
        fields.push(field("R_mismatch", String(mode.r_str())));
        if let Some(penalty) = per_variable_penalty {
            fields.push(field("per_variable_penalty", RValue::Doubles(penalty)));
        }
        if let Some(r) = region {
            fields.extend([
                field("Q_art", double(&r.q_art)),
                field("artifact_flag", Logical(r.artifact_flag)),
                field("artifact_evaluable", Logical(r.artifact_evaluable)),
                field("low_eigen_count", RValue::Integer(r.low_eigen_count as i32)),
                field("low_eigen_fraction", double(&r.low_eigen_fraction)),
                field("eig_delta", double(&r.eig_delta)),
                field("mode_label", String(r.mode_label())),
                field("R_mismatch_method", String(r.method.r_str())),
            ]);
        }
        if trace.is_some() {
            fields.push(field("R_mismatch_trace", P(Part::MismatchTrace(self))));
        }
        if init.is_some() {
            fields.push(mismatch_init_field(self));
        }
        if let Some(ser) = ser_model {
            fields.push(field("ser_model", P(Part::SerModel(ser))));
        }
        if let Some(bf) = bf_attenuation {
            fields.extend([
                field("bf_attenuation", P(Part::BfAttenuation(self))),
                field("R_sensitivity_flag", Logical(bf.flag)),
            ]);
        }
        fields.push(field("R_reliability_flag", Logical(*r_reliability_flag)));
        // susie_rss adds SER_fallback after susie_workhorse; a single-panel fit of a list of
        // panels has none.
        if *ser_fallback {
            fields.push(field("SER_fallback", Logical(*r_reliability_flag)));
        }
        fields
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_is_listed_once_under_a_name_of_its_own() {
        for (at, kind) in Kind::ALL.into_iter().enumerate() {
            assert_eq!(kind as usize, at, "{kind:?}");
        }
        assert_eq!(Kind::ALL.len(), Kind::SinglePanelFits as usize + 1);
        let mut names = Kind::ALL.map(Kind::name).to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Kind::ALL.len());
        assert_eq!(RValue::Number(RNum::Int(1)).kind(), Kind::Integer);
        assert_eq!(RValue::Number(RNum::Dbl(1.0)).kind(), Kind::Double);
        assert_eq!(RValue::Null.kind(), Kind::Null);
    }
}
