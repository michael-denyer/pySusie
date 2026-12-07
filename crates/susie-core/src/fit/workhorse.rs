//! `susie_workhorse(data, params)` over any data type: the greedy-L rounds, one IBSS run, and
//! refinement.
//!
//! Derived from: susieR 4134b03 `R/susie_workhorse.R` (`susie_workhorse`).
//!
//! Original work: the `FitData` trait, which stands for R's S3 dispatch on the data object at
//! this level, and the split between the loop and finalization so refinement can parallelize
//! candidate loops that draw no random numbers.

use super::ash::Ash;
use super::finalize::{self, SusieFit};
use super::ibss::{
    DataMethods, FitContext, Fitted, Individual, Model, PlainMode, Sink, UnmappableState,
    ibss_loop, initialize,
};
use super::inf::{self, InfMode};
use super::ss_methods::Ss;
use super::{greedy, refine};
use crate::data::params::Params;
use crate::data::trend::TrendFilterData;
use crate::data::{Error, IndividualData, RNum, SsData};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// Pre-loop configuration for `unmappable_effects`: replaces the `AshData<D>` and `InfData<D>`
/// pass-through `FitData` wrappers so `workhorse`, `greedy_rounds`, and `run_refine` monomorphize
/// only over the 6 concrete data types.
pub(crate) enum UnmappableSetup<'a> {
    None,
    Ash(Ash<'a>),
    Inf {
        eigen: inf::Eigen,
        /// Individual data keeps `omega_var` and `XtOmegay`; `cleanup_model.ss` removes them.
        keeps_omega: bool,
    },
}

/// What `susie_workhorse` asks of a data object.
pub(crate) trait FitData: Sync {
    type Methods<'a>: DataMethods
    where
        Self: 'a;

    /// The methods of the loop. They size their kernel threads from the calling thread's budget.
    fn methods<P: OracleProfile>(&self) -> Self::Methods<'_>;

    /// `get_var_y(data)`.
    fn var_y<P: OracleProfile>(&self) -> f64;

    /// `data$p`.
    fn p(&self) -> RNum;

    /// `ibss_finalize(data, params, model, ...)`.
    fn finalize<P: OracleProfile>(
        &self,
        params: &Params,
        model: Model,
        fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error>;

    /// `ibss_finalize` followed by SuSiE-inf's `cleanup_model.ss` when `keeps_omega` is false.
    fn finalize_with<P: OracleProfile>(
        &self,
        unmappable: &UnmappableSetup<'_>,
        params: &Params,
        model: Model,
        fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        let mut fit = self.finalize::<P>(params, model, fitted, ctx)?;
        if let UnmappableSetup::Inf {
            keeps_omega: false, ..
        } = unmappable
            && let Some(inf) = fit.unmappable.inf_mut()
        {
            inf.omega_var = None;
            inf.xt_omega_y = None;
        }
        Ok(fit)
    }

    /// `ibss_initialize` and the IBSS loop, up to the trimming of null effects. It draws no
    /// random numbers unless mismatch initialization samples its one-effect credible set.
    fn run<P: OracleProfile>(
        &self,
        unmappable: &UnmappableSetup<'_>,
        params: &Params,
        sink: &mut Sink<'_>,
    ) -> Result<(Model, Fitted), Error> {
        let methods = self.methods::<P>();
        let mut model = self.initialize_model::<P>(unmappable, params, &methods, sink.log)?;
        let fitted = match unmappable {
            UnmappableSetup::None => {
                let mode = PlainMode::new::<P>(methods, None, params, &model);
                ibss_loop::<P, _>(mode, params, &mut model, sink)?
            }
            UnmappableSetup::Ash(ash) => {
                let mode = PlainMode::new::<P>(methods, Some(ash), params, &model);
                ibss_loop::<P, _>(mode, params, &mut model, sink)?
            }
            UnmappableSetup::Inf { eigen, .. } => {
                let mode = InfMode::new::<P>(eigen, methods, params, &model);
                ibss_loop::<P, _>(mode, params, &mut model, sink)?
            }
        };
        Ok((model, fitted))
    }

    fn initialize_model<P: OracleProfile>(
        &self,
        unmappable: &UnmappableSetup<'_>,
        params: &Params,
        methods: &Self::Methods<'_>,
        log: &mut Vec<crate::data::Message>,
    ) -> Result<Model, Error> {
        let var_y = self.var_y::<P>();
        let mut model = initialize::<P, _>(methods, var_y, self.p(), params, log)?;
        if let UnmappableSetup::Ash(ash) = unmappable {
            model.unmappable =
                UnmappableState::Ash(ash.initial_state(model.alpha.nrow(), model.alpha.ncol()));
        }
        if let UnmappableSetup::Inf { eigen, .. } = unmappable {
            model.unmappable = UnmappableState::Inf(eigen.state::<P>(
                0.0,
                var_y,
                vec![0.0; model.alpha.ncol()],
                false,
            ));
        }
        Ok(model)
    }
}

impl FitData for IndividualData<'_> {
    type Methods<'a>
        = Individual<'a>
    where
        Self: 'a;

    fn methods<P: OracleProfile>(&self) -> Individual<'_> {
        Individual::new(self)
    }

    fn var_y<P: OracleProfile>(&self) -> f64 {
        reduce::var::<P>(self.y.values(), false)
    }

    fn p(&self) -> RNum {
        self.p
    }

    fn finalize<P: OracleProfile>(
        &self,
        params: &Params,
        model: Model,
        fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        finalize::ibss_finalize::<P>(self, params, model, fitted, ctx)
    }
}

impl FitData for TrendFilterData {
    type Methods<'a> = Individual<'a>;

    fn methods<P: OracleProfile>(&self) -> Individual<'_> {
        Individual::trend(self)
    }

    fn var_y<P: OracleProfile>(&self) -> f64 {
        reduce::var::<P>(&self.y.data, false)
    }

    fn p(&self) -> RNum {
        self.p
    }

    fn finalize<P: OracleProfile>(
        &self,
        params: &Params,
        model: Model,
        fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        finalize::ibss_finalize_trend::<P>(self, params, model, fitted, ctx)
    }
}

impl FitData for SsData<'_> {
    type Methods<'a>
        = Ss<'a>
    where
        Self: 'a;

    fn methods<P: OracleProfile>(&self) -> Ss<'_> {
        Ss::new(self)
    }

    /// `get_var_y.ss`.
    fn var_y<P: OracleProfile>(&self) -> f64 {
        self.yty / (self.n.value() - 1.0)
    }

    fn p(&self) -> RNum {
        self.p
    }

    fn finalize<P: OracleProfile>(
        &self,
        params: &Params,
        model: Model,
        fitted: Fitted,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        finalize::ibss_finalize_ss::<P>(self, params, model, fitted, ctx)
    }
}

/// `susie_workhorse(data, params)` without unmappable effects.
pub(crate) fn workhorse<P: OracleProfile, D: FitData>(
    data: &D,
    params: &Params,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    workhorse_with::<P, D>(data, &UnmappableSetup::None, params, ctx)
}

/// `susie_workhorse(data, params)` with an optional `unmappable_effects` setup.
pub(crate) fn workhorse_with<P: OracleProfile, D: FitData>(
    data: &D,
    unmappable: &UnmappableSetup<'_>,
    params: &Params,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    if let Some(step) = params.l_greedy {
        return greedy::greedy_rounds::<P, D>(data, unmappable, params, step, ctx);
    }
    let (model, fitted) = data.run::<P>(unmappable, params, &mut ctx.sink())?;
    let fit = data.finalize_with::<P>(unmappable, params, model, fitted, ctx)?;
    if params.refine && !fit.credible_sets().is_empty() {
        refine::run_refine::<P, D>(fit, data, params, ctx)
    } else {
        Ok(fit)
    }
}
