//! Public entry points (`susie`, `susie_ss`, `susie_rss`, `susie_workhorse*`, `ibss_initialize`)
//! and execution context types (`FitContext`, `Sink`, `Passes`, `SerTrace`).
//!
//! Derived from: susieR 4134b03 `R/susie.R` (`susie`, `susie_ss`, `susie_rss`) and
//! `R/susie_workhorse.R` (`susie_workhorse`).

use std::borrow::Cow;

use super::ash::{self, AshCache};
use super::finalize::SusieFit;
use super::ibss::initialize;
use super::individual_methods::Individual;
use super::inf;
use super::model::Model;
use super::workhorse::{UnmappableSetup, workhorse_with};
use crate::data::messages::unsupported;
use crate::data::params::{self, IndividualOptions, Params};
use crate::data::{
    Error, IndividualData, Matrix, Message, Response, RssInput, RssOptions, SampleSize, SsData,
    SsOptions, Vector, XMatrix, individual_data_constructor, sufficient_stats_constructor,
};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::rmath::rng::MersenneTwister;

/// The state of effect `l` after one `single_effect_update()`, as the golden format's trace
/// records it.
#[derive(Clone, Debug, PartialEq)]
pub struct SerTrace {
    /// The iteration, from 1.
    pub iter: u32,
    /// The effect, from 1.
    pub l: u32,
    pub alpha: Vec<f64>,
    pub mu: Vec<f64>,
    pub mu2: Vec<f64>,
    pub v: f64,
    pub lbf: f64,
    pub kl: f64,
    pub sigma2: f64,
}

/// What a fit reads besides the data and the params, and where it reports.
pub struct FitContext<'c> {
    /// R's random number stream, which credible-set purity draws from when a set has more
    /// variables than `n_purity`. Seed it as `set.seed()` before the R call.
    pub rng: &'c mut MersenneTwister,
    /// Every message and warning, in R's order, including those raised before an error.
    pub log: &'c mut Vec<Message>,
    /// When present, receives one record after every effect update.
    pub trace: Option<&'c mut Vec<SerTrace>>,
    /// When present, receives the count of products with the predictor matrix of the last IBSS
    /// run on this context. The candidate fits of refinement are not counted.
    pub passes: Option<&'c mut Passes>,
}

/// Where an IBSS loop reports. Mismatch initialization also uses the caller's RNG for SER purity.
pub(crate) struct Sink<'c> {
    pub rng: Option<&'c mut MersenneTwister>,
    pub log: &'c mut Vec<Message>,
    pub trace: Option<&'c mut Vec<SerTrace>>,
    pub passes: Option<&'c mut Passes>,
}

impl FitContext<'_> {
    pub(crate) fn sink(&mut self) -> Sink<'_> {
        Sink {
            rng: Some(self.rng),
            log: self.log,
            trace: self.trace.as_deref_mut(),
            passes: self.passes.as_deref_mut(),
        }
    }
}

/// How many products with the predictor matrix a fit took: `compute_Xb` calls for individual
/// data, `compute_Rv` and `compute_BR` calls for sufficient statistics. R computes
/// `computed + reused` of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Passes {
    /// Products the fit computed.
    pub computed: usize,
    /// Products R computes that the fit took from an earlier, bit-identical one.
    pub reused: usize,
}

/// `ibss_initialize(data, params)` for the data and params `susie(..., init_only = TRUE)`
/// returns, which here is [`individual_data_constructor`]'s result. The messages `model_init`
/// raises are dropped; a fit reports them.
pub fn ibss_initialize<P: OracleProfile>(
    data: &IndividualData<'_>,
    params: &Params,
) -> Result<Model, Error> {
    let var_y = reduce::var::<P>(data.y.values(), false);
    initialize::<P, _>(
        &Individual::new(data),
        var_y,
        data.p,
        params,
        &mut Vec::new(),
    )
}

/// `susie_workhorse(data, params)` for individual data: the greedy-L rounds when `L_greedy` is
/// set, else one IBSS run, then refinement when `refine` is set.
pub fn susie_workhorse<P: OracleProfile>(
    data: &IndividualData<'_>,
    params: &Params,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let unmappable = individual_unmappable::<P>(data, params, ctx.log)?;
    workhorse_with::<P, _>(data, &unmappable, params, ctx)
}

pub(crate) fn individual_unmappable<'a, P: OracleProfile>(
    data: &'a IndividualData<'a>,
    params: &Params,
    log: &mut Vec<Message>,
) -> Result<UnmappableSetup<'a>, Error> {
    Ok(match params.unmappable_effects {
        params::Unmappable::None => UnmappableSetup::Plain(None),
        params::Unmappable::Inf => inf::individual::<P>(data)?,
        u => UnmappableSetup::Plain(Some(ash::individual(
            data,
            u,
            Cow::Owned(AshCache::individual::<P>(data, log)?),
        ))),
    })
}

/// `susie(X, y, ...)`: construct the data and params, then run [`susie_workhorse`].
///
/// `susie(..., init_only = TRUE)` is [`individual_data_constructor`], whose result
/// [`ibss_initialize`] and [`susie_workhorse`] take. Those two build the `unmappable_effects`
/// setup themselves; the Python API adds it once with [`super::phases::PreparedFit::new`].
pub fn susie<'a, P: OracleProfile>(
    x: impl Into<XMatrix<'a>>,
    y: impl Into<Response<'a>>,
    opts: &IndividualOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let built = individual_data_constructor::<P>(x, y, opts, ctx.log)?;
    susie_workhorse::<P>(&built.data, &built.params, ctx)
}

/// The fits susieR returns from `inf` with NIG on sufficient statistics are by accident: it
/// stops with "replacement has length zero" (`oracle/probes/inf-combinations.R`).
fn refuse_inf_nig(params: &Params) -> Result<(), Error> {
    if params.estimate_residual_method == params::ResidualMethod::Nig {
        return Err(unsupported(
            "unmappable_effects = \"inf\" with estimate_residual_method = \"NIG\" in susie_ss and \
             susie_rss (susieR stops by accident with \"replacement has length zero\")",
        ));
    }
    Ok(())
}

/// Builds the [`UnmappableSetup`] for sufficient statistics (shared by `susie_ss` and `susie_rss`).
pub(crate) fn ss_unmappable<'a, P: OracleProfile>(
    data: &'a SsData<'a>,
    params: &Params,
    log: &mut Vec<Message>,
) -> Result<UnmappableSetup<'a>, Error> {
    match params.unmappable_effects {
        params::Unmappable::None => Ok(UnmappableSetup::Plain(None)),
        params::Unmappable::Inf => {
            refuse_inf_nig(params)?;
            inf::sufficient_stats::<P>(data, log)
        }
        u => Ok(UnmappableSetup::Plain(Some(ash::sufficient_stats(
            data,
            u,
            Cow::Owned(AshCache::sufficient_stats(data, log)?),
        )))),
    }
}

/// `susie_workhorse(data, params)` for sufficient statistics.
pub fn susie_workhorse_ss<P: OracleProfile>(
    data: &SsData<'_>,
    params: &Params,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let unmappable = ss_unmappable::<P>(data, params, ctx.log)?;
    workhorse_with::<P, _>(data, &unmappable, params, ctx)
}

/// `susie_ss(XtX, Xty, yty, n, ...)`: construct the data and params, then run
/// [`susie_workhorse_ss`].
pub fn susie_ss<P: OracleProfile>(
    xtx: Matrix<'_>,
    xty: Vector<'_>,
    yty: f64,
    n: SampleSize,
    opts: &SsOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let built = sufficient_stats_constructor::<P>(xtx, xty, yty, n, opts, ctx.log)?;
    susie_workhorse_ss::<P>(&built.data, &built.params, ctx)
}

/// `susie_rss(z, R, n, ...)`: construct the data and params, then run [`susie_workhorse_ss`]. A
/// list of panels goes to [`super::panels::susie_rss_panels`].
pub fn susie_rss<P: OracleProfile>(
    input: RssInput<'_>,
    opts: &RssOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    use crate::data::rss::{Reference, prelude, single_panel};
    let (prelude, reference) = prelude::<P>(input, opts, ctx.log)?;
    let mut fit = match reference {
        Reference::List(panels) => {
            super::panels::susie_rss_panels::<P>(prelude, &panels, opts, ctx)?
        }
        Reference::One(panel) => {
            rss_workhorse::<P>(single_panel::<P>(prelude, panel, opts, ctx.log)?, ctx)?
        }
    };
    // SER_fallback mirrors R_reliability_flag.
    if let Some(m) = fit.mismatch.as_mut() {
        m.ser_fallback = true;
    }
    Ok(fit)
}

/// `susie_workhorse` on what `summary_stats_constructor` built for a single panel.
pub(crate) fn rss_workhorse<P: OracleProfile>(
    built: crate::data::Constructed<crate::data::RssData<'_>>,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let unmappable = ss_unmappable::<P>(&built.data.ss, &built.params, ctx.log)?;
    workhorse_with::<P, _>(&built.data, &unmappable, &built.params, ctx)
}
