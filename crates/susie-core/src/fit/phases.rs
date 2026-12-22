//! Prepared inputs and independently callable phases of the existing IBSS workhorse.
//!
//! Derived from: susieR 4134b03 `R/iterative_bayesian_stepwise_selection.R`
//! (`ibss_initialize`, `ibss_finalize`) and `R/model_methods.R` (`get_objective`).

use super::entry::{individual_unmappable, ss_unmappable};
use super::hooks::PriorHooks;
use super::ibss::{
    DataMethods, Fitted, PlainMode, ibss_loop, initialize_mismatch, objective_with_slots,
};
use super::inf::InfMode;
use super::mismatch::Mismatch;
use super::workhorse::{FitData, UnmappableSetup, workhorse_with};
use super::{FitContext, Model, Passes, SusieFit};
use crate::data::messages::unsupported;
use crate::data::params::{Params, Unmappable};
use crate::data::{Constructed, Error, IndividualData, RssData, SsData, TrendFilterData};
use crate::rmath::profile::OracleProfile;
use crate::rss_lambda::RssLambdaData;

/// The owned data and validated parameters from a SuSiE constructor.
#[derive(Clone)]
pub enum PreparedFit {
    Individual(Constructed<IndividualData<'static>>),
    Sufficient(Constructed<SsData<'static>>),
    Rss(Constructed<RssData<'static>>),
    Lambda(Constructed<RssLambdaData<'static>>),
    Trend(Constructed<TrendFilterData>),
}

/// The state between initialization and finalization. Mismatch state is kept with the working
/// model because it affects the objective and the final diagnostics.
#[derive(Clone)]
pub struct IbssState {
    pub model: Model,
    mismatch: Option<Mismatch>,
}

impl IbssState {
    pub fn from_hook_model(model: Model) -> Self {
        IbssState {
            model,
            mismatch: None,
        }
    }
}

macro_rules! dispatch {
    ($prepared:expr, $log:expr, |$data:ident, $params:ident, $unmappable:ident| $body:expr) => {
        match $prepared {
            PreparedFit::Individual(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = individual_unmappable::<P>($data, $params, $log)?;
                $body
            }
            PreparedFit::Sufficient(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = ss_unmappable::<P>($data, $params, $log)?;
                $body
            }
            PreparedFit::Rss(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = ss_unmappable::<P>(&$data.ss, $params, $log)?;
                $body
            }
            PreparedFit::Lambda(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = UnmappableSetup::None;
                $body
            }
            PreparedFit::Trend(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = UnmappableSetup::None;
                $body
            }
        }
    };
}

impl PreparedFit {
    /// The fitted values of a standalone model whose posterior was replaced.
    pub fn fitted<P: OracleProfile>(&self, model: &Model) -> Vec<f64> {
        let coefficients = super::model::start_effect::<P>(model);
        match self {
            Self::Individual(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
            Self::Sufficient(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
            Self::Rss(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
            Self::Lambda(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
            Self::Trend(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Individual(_) => "individual",
            Self::Sufficient(_) => "ss",
            Self::Rss(_) => "rss",
            Self::Lambda(_) => "rss_lambda",
            Self::Trend(_) => "trendfilter",
        }
    }

    pub fn params(&self) -> &Params {
        match self {
            Self::Individual(x) => &x.params,
            Self::Sufficient(x) => &x.params,
            Self::Rss(x) => &x.params,
            Self::Lambda(x) => &x.params,
            Self::Trend(x) => &x.params,
        }
    }

    pub fn initialize<P: OracleProfile>(
        &self,
        ctx: &mut FitContext<'_>,
    ) -> Result<IbssState, Error> {
        dispatch!(self, ctx.log, |data, params, unmappable| {
            let methods = data.methods::<P>();
            let mut model = data.initialize_model::<P>(&unmappable, params, &methods, ctx.log)?;
            let mismatch = match &unmappable {
                UnmappableSetup::None | UnmappableSetup::Ash(_) => {
                    let ash = match &unmappable {
                        UnmappableSetup::Ash(ash) => Some(ash),
                        _ => None,
                    };
                    let mut mode = PlainMode::new::<P>(methods, ash, params, &model);
                    initialize_mismatch::<P, _>(&mut mode, params, &mut model, &mut ctx.sink())?.0
                }
                UnmappableSetup::Inf(eigen) => {
                    let mut mode = InfMode::new::<P>(eigen, methods, params, &model);
                    initialize_mismatch::<P, _>(&mut mode, params, &mut model, &mut ctx.sink())?.0
                }
            };
            Ok(IbssState { model, mismatch })
        })
    }

    pub fn objective<P: OracleProfile>(
        &self,
        state: &IbssState,
        log: &mut Vec<crate::data::Message>,
    ) -> Result<f64, Error> {
        dispatch!(self, log, |data, params, unmappable| {
            let model = &state.model;
            let methods = data.methods::<P>();
            let mut passes = Passes::default();
            match &unmappable {
                UnmappableSetup::None | UnmappableSetup::Ash(_) => {
                    let ash = match &unmappable {
                        UnmappableSetup::Ash(ash) => Some(ash),
                        _ => None,
                    };
                    let mut mode = PlainMode::new::<P>(methods, ash, params, model);
                    objective_with_slots::<P, _>(
                        &mut mode,
                        model,
                        state.mismatch.as_ref(),
                        &mut passes,
                    )
                    .map(|(objective, _)| objective)
                }
                UnmappableSetup::Inf(eigen) => {
                    let mut mode = InfMode::new::<P>(eigen, methods, params, model);
                    objective_with_slots::<P, _>(
                        &mut mode,
                        model,
                        state.mismatch.as_ref(),
                        &mut passes,
                    )
                    .map(|(objective, _)| objective)
                }
            }
        })
    }

    pub fn finalize<P: OracleProfile>(
        &self,
        mut state: IbssState,
        niter: usize,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        if state.model.lbf_grid.iter().all(Option::is_none) {
            state.model.lbf_grid.clear();
        }
        let fitted = Fitted {
            elbo: Vec::new(),
            niter,
            snapshots: Vec::new(),
            lambda_bias: state.mismatch.as_ref().and_then(Mismatch::lambda_bias),
            mismatch: state.mismatch.map(Mismatch::take),
            mixture: None,
        };
        match self {
            Self::Individual(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
            Self::Sufficient(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
            Self::Rss(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
            Self::Lambda(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
            Self::Trend(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
        }
    }

    pub fn workhorse<P: OracleProfile>(&self, ctx: &mut FitContext<'_>) -> Result<SusieFit, Error> {
        dispatch!(self, ctx.log, |data, params, unmappable| {
            workhorse_with::<P, _>(data, &unmappable, params, ctx)
        })
    }

    pub fn workhorse_with_hooks<P: OracleProfile>(
        &self,
        hooks: &mut dyn PriorHooks,
        ctx: &mut FitContext<'_>,
    ) -> Result<SusieFit, Error> {
        let params = self.params();
        if params.prior.grid().is_some() {
            return self.workhorse::<P>(ctx);
        }
        if params.use_nig()
            || params.unmappable_effects == Unmappable::Inf
            || params.l_greedy.is_some()
            || params.refine
        {
            return Err(unsupported(
                "custom prior hooks with NIG, SuSiE-inf, greedy L, or refinement",
            ));
        }
        dispatch!(self, ctx.log, |data, params, unmappable| {
            let methods = data.methods::<P>();
            if methods.mismatch_ref().is_some() {
                return Err(unsupported(
                    "custom prior hooks with R_finite or R_mismatch",
                ));
            }
            let mut model = data.initialize_model::<P>(&unmappable, params, &methods, ctx.log)?;
            let ash = match &unmappable {
                UnmappableSetup::Ash(ash) => Some(ash),
                _ => None,
            };
            let mode = PlainMode::new::<P>(methods, ash, params, &model).with_hooks(hooks);
            let fitted = ibss_loop::<P, _>(mode, params, &mut model, &mut ctx.sink())?;
            data.finalize::<P>(params, model, fitted, ctx)
        })
    }
}
