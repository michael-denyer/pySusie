//! Prepared inputs and independently callable phases of the existing IBSS workhorse.
//!
//! Derived from: susieR 4134b03 `R/iterative_bayesian_stepwise_selection.R`
//! (`ibss_initialize`, `ibss_finalize`) and `R/model_methods.R` (`get_objective`).

use std::borrow::Cow;

use super::ash::{self, AshCache};
use super::entry::{individual_unmappable, ss_unmappable};
use super::hooks::PriorHooks;
use super::ibss::{
    DataMethods, Fitted, PlainMode, ibss_loop, initialize_mismatch, objective_with_slots,
};
use super::inf::{Eigen, InfMode};
use super::mismatch::Mismatch;
use super::workhorse::{FitData, UnmappableSetup, workhorse_with};
use super::{FitContext, Model, Passes, SusieFit};
use crate::data::messages::unsupported;
use crate::data::params::{Params, ResidualMethod, Unmappable};
use crate::data::{Constructed, Error, IndividualData, RssData, SsData, TrendFilterData};
use crate::rmath::profile::OracleProfile;
use crate::rss_lambda::RssLambdaData;

/// The owned data and validated parameters from a SuSiE constructor.
#[derive(Clone)]
pub enum PreparedData {
    Individual(Constructed<IndividualData<'static>>),
    Sufficient(Constructed<SsData<'static>>),
    Rss(Constructed<RssData<'static>>),
    Lambda(Constructed<RssLambdaData<'static>>),
    Trend(Constructed<TrendFilterData>),
}

/// The prepared data with what `configure_data` adds for `unmappable_effects`, which
/// `initialize`, `objective` and `workhorse` read, built once here as susieR's constructor builds
/// it.
#[derive(Clone)]
pub struct PreparedFit {
    data: PreparedData,
    configured: Option<Configured>,
}

/// What `configure_data` adds: the eigendecomposition of `"inf"`, or the correlation matrix and
/// LD neighbourhoods of `"ash"` and `"ash_filter_archived"`.
#[derive(Clone)]
enum Configured {
    Inf(Eigen),
    Ash(AshCache),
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
    ($prepared:expr, $log:expr, |$data:ident, $params:ident, $unmappable:ident| $body:expr) => {{
        let prepared = $prepared;
        match &prepared.data {
            PreparedData::Individual(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = match &prepared.configured {
                    Some(Configured::Inf(eigen)) => UnmappableSetup::Inf(Cow::Borrowed(eigen)),
                    Some(Configured::Ash(cache)) => UnmappableSetup::Ash(ash::individual(
                        $data,
                        $params.unmappable_effects,
                        Cow::Borrowed(cache),
                    )),
                    None => individual_unmappable::<P>($data, $params, $log)?,
                };
                $body
            }
            PreparedData::Sufficient(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = match &prepared.configured {
                    Some(Configured::Inf(eigen)) => UnmappableSetup::Inf(Cow::Borrowed(eigen)),
                    Some(Configured::Ash(cache)) => UnmappableSetup::Ash(ash::sufficient_stats(
                        $data,
                        $params.unmappable_effects,
                        Cow::Borrowed(cache),
                    )),
                    None => ss_unmappable::<P>($data, $params, $log)?,
                };
                $body
            }
            PreparedData::Rss(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = match &prepared.configured {
                    Some(Configured::Inf(eigen)) => UnmappableSetup::Inf(Cow::Borrowed(eigen)),
                    Some(Configured::Ash(cache)) => UnmappableSetup::Ash(ash::sufficient_stats(
                        &$data.ss,
                        $params.unmappable_effects,
                        Cow::Borrowed(cache),
                    )),
                    None => ss_unmappable::<P>(&$data.ss, $params, $log)?,
                };
                $body
            }
            PreparedData::Lambda(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = UnmappableSetup::None;
                $body
            }
            PreparedData::Trend(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = UnmappableSetup::None;
                $body
            }
        }
    }};
}

/// The ash setup, or nothing where the port refuses it as unsupported: a column without
/// variance, a low-rank `X` in `susie_rss`, or `n = 2`. susieR's constructor accepts those inputs
/// and fails, if at all, in `susie_workhorse`, so each phase rebuilds the setup and refuses as a
/// full fit does (`tests::refused_ash_setup_errors_in_the_phases`). Those refusals come before
/// the setup logs anything. Any other error is susieR's own from `configure_data`, such as an
/// infinite entry of `X`, which stops its constructor, so it is raised here.
fn ash_cache(setup: Result<AshCache, Error>) -> Result<Option<Configured>, Error> {
    match setup {
        Ok(cache) => Ok(Some(Configured::Ash(cache))),
        Err(Error::Unsupported(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

impl PreparedFit {
    /// Adds what `configure_data` builds in susieR's constructor, with its messages: the `inf`
    /// eigendecomposition, logging the rank warning of a pivoted Cholesky here and in no phase
    /// (`tests::inf_rank_warning_comes_from_preparation_alone`), or the ash correlation matrix
    /// and LD neighbourhoods. With NIG on sufficient statistics, which `ss_unmappable` refuses
    /// when a phase runs, it builds nothing for `inf`. Neither does an ash setup the port refuses,
    /// see [`ash_cache`].
    pub fn new<P: OracleProfile>(
        data: PreparedData,
        log: &mut Vec<crate::data::Message>,
    ) -> Result<Self, Error> {
        let ss_configured = |data: &SsData<'_>, params: &Params, log: &mut Vec<_>| {
            Ok::<_, Error>(match params.unmappable_effects {
                Unmappable::None => None,
                Unmappable::Inf if params.estimate_residual_method == ResidualMethod::Nig => None,
                Unmappable::Inf => Some(Configured::Inf(Eigen::of_ss::<P>(data, log)?)),
                _ => ash_cache(AshCache::sufficient_stats(data, log))?,
            })
        };
        let configured = match &data {
            PreparedData::Individual(x) => match x.params.unmappable_effects {
                Unmappable::None => None,
                Unmappable::Inf => Some(Configured::Inf(Eigen::of_individual::<P>(&x.data)?)),
                _ => ash_cache(AshCache::individual::<P>(&x.data, log))?,
            },
            PreparedData::Sufficient(x) => ss_configured(&x.data, &x.params, log)?,
            PreparedData::Rss(x) => ss_configured(&x.data.ss, &x.params, log)?,
            PreparedData::Lambda(_) | PreparedData::Trend(_) => None,
        };
        Ok(PreparedFit { data, configured })
    }

    /// The fitted values of a standalone model whose posterior was replaced.
    pub fn fitted<P: OracleProfile>(&self, model: &Model) -> Vec<f64> {
        let coefficients = super::model::start_effect::<P>(model);
        match &self.data {
            PreparedData::Individual(x) => {
                x.data.methods::<P>().reference_multiply::<P>(&coefficients)
            }
            PreparedData::Sufficient(x) => {
                x.data.methods::<P>().reference_multiply::<P>(&coefficients)
            }
            PreparedData::Rss(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
            PreparedData::Lambda(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
            PreparedData::Trend(x) => x.data.methods::<P>().reference_multiply::<P>(&coefficients),
        }
    }

    pub fn kind(&self) -> &'static str {
        match &self.data {
            PreparedData::Individual(_) => "individual",
            PreparedData::Sufficient(_) => "ss",
            PreparedData::Rss(_) => "rss",
            PreparedData::Lambda(_) => "rss_lambda",
            PreparedData::Trend(_) => "trendfilter",
        }
    }

    pub fn params(&self) -> &Params {
        match &self.data {
            PreparedData::Individual(x) => &x.params,
            PreparedData::Sufficient(x) => &x.params,
            PreparedData::Rss(x) => &x.params,
            PreparedData::Lambda(x) => &x.params,
            PreparedData::Trend(x) => &x.params,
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
        niter: Option<usize>,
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
        match &self.data {
            PreparedData::Individual(x) => {
                x.data.finalize::<P>(&x.params, state.model, fitted, ctx)
            }
            PreparedData::Sufficient(x) => {
                x.data.finalize::<P>(&x.params, state.model, fitted, ctx)
            }
            PreparedData::Rss(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
            PreparedData::Lambda(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
            PreparedData::Trend(x) => x.data.finalize::<P>(&x.params, state.model, fitted, ctx),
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

#[cfg(all(test, oracle_profile))]
mod tests {
    use super::*;
    use crate::data::{
        IndividualOptions, Matrix, Message, RNum, RssInput, RssOptions, SsOptions, Vector,
        individual_data_constructor, sufficient_stats_constructor, summary_stats_constructor,
    };
    use crate::fit::entry::{susie, susie_rss, susie_ss};
    use crate::rmath::lapack::RANK_DEFICIENT;
    use crate::rmath::profile::{Binary64, Host as P};
    use crate::rmath::reduce;
    use crate::rmath::rng::MersenneTwister;

    const KINDS: [&str; 3] = ["individual", "ss", "rss"];

    /// Centred columns. With `n = 5` and `p = 10`, `XtX` has rank 4 and `n + 1 < p` sends
    /// `Eigen::of_ss` to the pivoted Cholesky, which warns; with `n = 20` and `p = 5` it takes
    /// the symmetric eigendecomposition, which does not.
    struct Inputs {
        n: usize,
        p: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        xtx: Vec<f64>,
        xty: Vec<f64>,
        yty: f64,
        r: Vec<f64>,
        z: Vec<f64>,
    }

    fn inputs(n: usize, p: usize) -> Inputs {
        let mut x = vec![0.0; n * p];
        for j in 0..p {
            let col = &mut x[j * n..(j + 1) * n];
            for (i, v) in col.iter_mut().enumerate() {
                *v = ((i + 1) * (j + 2) % 7) as f64 + 0.3 * (i * j) as f64;
            }
            let mean = reduce::sum::<P>(col, false) / n as f64;
            col.iter_mut().for_each(|v| *v -= mean);
        }
        let mut y: Vec<f64> = (0..n)
            .map(|i| ((i * 5 + 3) % 9) as f64 * 0.4 - 1.1)
            .collect();
        let mean = reduce::sum::<P>(&y, false) / n as f64;
        y.iter_mut().for_each(|v| *v -= mean);
        let dot = |a: &[f64], b: &[f64]| {
            let products: Vec<f64> = a.iter().zip(b).map(|(u, v)| u * v).collect();
            reduce::sum::<P>(&products, false)
        };
        let column = |j: usize| &x[j * n..(j + 1) * n];
        let xtx: Vec<f64> = (0..p * p)
            .map(|k| dot(column(k % p), column(k / p)))
            .collect();
        let xty: Vec<f64> = (0..p).map(|j| dot(column(j), &y)).collect();
        let yty = dot(&y, &y);
        let diag = |j: usize| xtx[j * (p + 1)];
        let r = (0..p * p)
            .map(|k| xtx[k] / (diag(k % p) * diag(k / p)).sqrt())
            .collect();
        let z = (0..p)
            .map(|j| xty[j] / (diag(j) * yty / (n as f64 - 1.0)).sqrt())
            .collect();
        Inputs {
            n,
            p,
            x,
            y,
            xtx,
            xty,
            yty,
            r,
            z,
        }
    }

    fn options(unmappable: Unmappable) -> (IndividualOptions, SsOptions, RssOptions) {
        let mut individual = IndividualOptions::default();
        let mut ss = SsOptions::default();
        let mut rss = RssOptions::default();
        for common in [&mut individual.common, &mut ss.common, &mut rss.common] {
            common.l = Some(2.0);
            common.unmappable_effects = unmappable;
        }
        (individual, ss, rss)
    }

    fn rss_input(d: &Inputs) -> RssInput<'_> {
        RssInput {
            z: Some(Vector::new(&d.z[..]).into()),
            r: Some(Matrix::new(d.p, d.p, &d.r[..], None).unwrap().into()),
            n: Some(RNum::Dbl(d.n as f64).into()),
            ..RssInput::default()
        }
    }

    fn prepare<Q: OracleProfile>(
        kind: &str,
        d: &Inputs,
        unmappable: Unmappable,
        log: &mut Vec<Message>,
    ) -> PreparedFit {
        let (individual, ss, rss) = options(unmappable);
        let data = match kind {
            "individual" => {
                let x = Matrix::new(d.n, d.p, d.x.as_slice(), None)
                    .unwrap()
                    .into_owned();
                let y = Vector::new(d.y.as_slice()).into_owned();
                PreparedData::Individual(
                    individual_data_constructor::<Q>(x, y, &individual, log).unwrap(),
                )
            }
            "ss" => {
                let xtx = Matrix::new(d.p, d.p, d.xtx.as_slice(), None)
                    .unwrap()
                    .into_owned();
                let xty = Vector::new(&d.xty[..]);
                let n = RNum::Dbl(d.n as f64).into();
                PreparedData::Sufficient(
                    sufficient_stats_constructor::<Q>(xtx, xty, d.yty, n, &ss, log).unwrap(),
                )
            }
            _ => {
                let built = summary_stats_constructor::<Q>(rss_input(d), &rss, log).unwrap();
                PreparedData::Rss(Constructed {
                    data: built.data.into_owned(),
                    params: built.params,
                })
            }
        };
        PreparedFit::new::<Q>(data, log).unwrap()
    }

    /// The full fit through `susie`, `susie_ss` or `susie_rss`, with its log.
    fn full_fit<Q: OracleProfile>(
        kind: &str,
        d: &Inputs,
        unmappable: Unmappable,
    ) -> (Vec<Message>, Result<String, Error>) {
        let (individual, ss, rss) = options(unmappable);
        let mut rng = MersenneTwister::set_seed(1);
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        let fit = match kind {
            "individual" => {
                let x = Matrix::new(d.n, d.p, d.x.as_slice(), None).unwrap();
                susie::<Q>(x, Vector::new(d.y.as_slice()), &individual, &mut ctx)
            }
            "ss" => {
                let xtx = Matrix::new(d.p, d.p, d.xtx.as_slice(), None).unwrap();
                let n = RNum::Dbl(d.n as f64).into();
                susie_ss::<Q>(xtx, Vector::new(&d.xty[..]), d.yty, n, &ss, &mut ctx)
            }
            _ => susie_rss::<Q>(rss_input(d), &rss, &mut ctx),
        }
        .map(|fit| format!("{fit:?}"));
        (log, fit)
    }

    /// Every phase in the order of the Python API, with the log of each call and the debug form
    /// of what it returned, which tells apart any two different `f64`.
    fn phases<Q: OracleProfile>(prepared: &PreparedFit) -> Vec<(Vec<Message>, String)> {
        let mut rng = MersenneTwister::set_seed(1);
        let mut calls = Vec::new();
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        let state = prepared.initialize::<Q>(&mut ctx).unwrap();
        calls.push((std::mem::take(ctx.log), format!("{:?}", state.model)));
        for _ in 0..2 {
            let objective = prepared.objective::<Q>(&state, ctx.log).unwrap();
            calls.push((
                std::mem::take(ctx.log),
                format!("{:?}", objective.to_bits()),
            ));
        }
        let fit = prepared.finalize::<Q>(state, None, &mut ctx).unwrap();
        calls.push((std::mem::take(ctx.log), format!("{fit:?}")));
        let fit = prepared.workhorse::<Q>(&mut ctx).unwrap();
        calls.push((std::mem::take(ctx.log), format!("{fit:?}")));
        calls
    }

    fn rank_warnings(log: &[Message]) -> usize {
        log.iter()
            .filter(|m| **m == Message::r_warning(RANK_DEFICIENT))
            .count()
    }

    /// The counts of a probe on the macOS oracle (susieR 4134b03), in which pySusie's
    /// `susie_ss(init_only=True)`, an option only Python has, is `sufficient_stats_constructor`.
    /// With a rank-deficient `XtX`, `susie_ss` and `susie_rss` warn once in that constructor,
    /// last among its messages, and once in a full fit. `ibss_initialize`, `get_objective`
    /// (twice), `ibss_finalize` and `susie_workhorse` on the prepared data never warn. Individual
    /// data, whose decomposition is an SVD, and a full-rank `XtX` warn nowhere.
    #[test]
    fn inf_rank_warning_comes_from_preparation_alone() {
        for (n, p) in [(5, 10), (20, 5)] {
            let d = inputs(n, p);
            for kind in KINDS {
                let warns = usize::from(n + 1 < p && kind != "individual");
                let mut log = Vec::new();
                let prepared = prepare::<P>(kind, &d, Unmappable::Inf, &mut log);
                assert_eq!(rank_warnings(&log), warns, "{kind} {n}x{p}");
                if warns == 1 {
                    assert_eq!(
                        log.last(),
                        Some(&Message::r_warning(RANK_DEFICIENT)),
                        "{kind}"
                    );
                }
                let counts: Vec<usize> = phases::<P>(&prepared)
                    .iter()
                    .map(|(log, _)| rank_warnings(log))
                    .collect();
                assert_eq!(counts, [0; 5], "{kind} {n}x{p}");
                assert_eq!(
                    rank_warnings(&full_fit::<P>(kind, &d, Unmappable::Inf).0),
                    warns,
                    "{kind} {n}x{p}"
                );
            }
        }
    }

    /// A prepared fit without its stored decomposition builds it in `initialize`, `objective`
    /// and `workhorse`, as those phases did before it was stored. Both give the same bits and,
    /// rank warnings aside, the same messages in the same order. The prepared workhorse is the
    /// full fit. `finalize` reads no decomposition, so its comparison only guards the order of
    /// the calls; `oracle/macos/equivalence.sh` compares finalized fits with the oracle.
    #[test]
    fn stored_inf_decomposition_changes_no_phase_output() {
        for (n, p) in [(5, 10), (20, 5)] {
            let d = inputs(n, p);
            for kind in KINDS {
                let prepared = prepare::<P>(kind, &d, Unmappable::Inf, &mut Vec::new());
                assert!(
                    matches!(prepared.configured, Some(Configured::Inf(_))),
                    "{kind}"
                );
                let rebuilt = PreparedFit {
                    data: prepared.data.clone(),
                    configured: None,
                };
                let stored = phases::<P>(&prepared);
                let without = phases::<P>(&rebuilt);
                for (call, ((log, out), (log_rebuilt, out_rebuilt))) in
                    stored.iter().zip(&without).enumerate()
                {
                    assert_eq!(out, out_rebuilt, "{kind} {n}x{p} call {call}");
                    let others: Vec<&Message> = log_rebuilt
                        .iter()
                        .filter(|m| **m != Message::r_warning(RANK_DEFICIENT))
                        .collect();
                    assert_eq!(log.iter().collect::<Vec<_>>(), others, "{kind} call {call}");
                }
                assert_eq!(
                    Ok(&stored[4].1),
                    full_fit::<P>(kind, &d, Unmappable::Inf).1.as_ref(),
                    "{kind} {n}x{p}"
                );
            }
        }
    }

    /// `cleanup_model.ss` drops `omega_var` and `XtOmegay` from sufficient-statistics fits, and
    /// individual data keeps them.
    #[test]
    fn finalize_keeps_omega_on_individual_data_alone() {
        let d = inputs(5, 10);
        for kind in KINDS {
            let prepared = prepare::<P>(kind, &d, Unmappable::Inf, &mut Vec::new());
            let mut rng = MersenneTwister::set_seed(1);
            let mut log = Vec::new();
            let mut ctx = FitContext {
                rng: &mut rng,
                log: &mut log,
                trace: None,
                passes: None,
            };
            let state = prepared.initialize::<P>(&mut ctx).unwrap();
            for fit in [
                prepared.finalize::<P>(state, None, &mut ctx).unwrap(),
                prepared.workhorse::<P>(&mut ctx).unwrap(),
            ] {
                let inf = fit.unmappable.inf().expect("an inf fit");
                let kept = kind == "individual";
                assert_eq!(inf.omega_var.is_some(), kept, "{kind}");
                assert_eq!(inf.xt_omega_y.is_some(), kept, "{kind}");
            }
        }
    }

    const ASH: [Unmappable; 2] = [Unmappable::Ash, Unmappable::AshFilterArchived];

    /// A prepared ash fit without its stored setup builds it in every phase, as the phases did
    /// before it was stored. Both give the same bits and the same messages, and the prepared
    /// workhorse is the full fit. `finalize` reads no setup, so its comparison only guards the
    /// order of the calls. `Binary64`, because the macOS `Host` refuses ash.
    #[test]
    fn stored_ash_setup_changes_no_phase_output() {
        let d = inputs(20, 5);
        for unmappable in ASH {
            for kind in KINDS {
                let mut log = Vec::new();
                let prepared = prepare::<Binary64>(kind, &d, unmappable, &mut log);
                assert!(
                    matches!(prepared.configured, Some(Configured::Ash(_))),
                    "{kind} {unmappable:?}"
                );
                let rebuilt = PreparedFit {
                    data: prepared.data.clone(),
                    configured: None,
                };
                let stored = phases::<Binary64>(&prepared);
                let without = phases::<Binary64>(&rebuilt);
                assert_eq!(stored, without, "{kind} {unmappable:?}");
                let (full_log, full) = full_fit::<Binary64>(kind, &d, unmappable);
                assert_eq!(Ok(&stored[4].1), full.as_ref(), "{kind} {unmappable:?}");
                log.extend(stored[4].0.iter().cloned());
                assert_eq!(log, full_log, "{kind} {unmappable:?}");
            }
        }
    }

    /// `d` with its columns in reverse order, whose correlation matrix and LD neighbourhoods
    /// differ from those of `d`.
    fn reversed(d: &Inputs) -> Inputs {
        let (n, p) = (d.n, d.p);
        let flip = |m: &[f64]| -> Vec<f64> {
            (0..p * p)
                .map(|k| m[(p - 1 - k % p) + (p - 1 - k / p) * p])
                .collect()
        };
        Inputs {
            n,
            p,
            x: (0..p)
                .rev()
                .flat_map(|j| d.x[j * n..(j + 1) * n].to_vec())
                .collect(),
            y: d.y.clone(),
            xtx: flip(&d.xtx),
            xty: d.xty.iter().rev().copied().collect(),
            yty: d.yty,
            r: flip(&d.r),
            z: d.z.iter().rev().copied().collect(),
        }
    }

    /// The phases read the stored setup and build none of their own: with the setup of other
    /// data stored in its place, the prepared workhorse is no longer the full fit.
    #[test]
    fn phases_read_the_stored_ash_setup() {
        let d = inputs(20, 5);
        for kind in KINDS {
            let prepared = prepare::<Binary64>(kind, &d, Unmappable::Ash, &mut Vec::new());
            let other = prepare::<Binary64>(kind, &reversed(&d), Unmappable::Ash, &mut Vec::new());
            let swapped = PreparedFit {
                data: prepared.data.clone(),
                configured: other.configured,
            };
            let honest = phases::<Binary64>(&prepared);
            assert_ne!(honest[4].1, phases::<Binary64>(&swapped)[4].1, "{kind}");
        }
    }

    fn fit_context<'c>(rng: &'c mut MersenneTwister, log: &'c mut Vec<Message>) -> FitContext<'c> {
        FitContext {
            rng,
            log,
            trace: None,
            passes: None,
        }
    }

    /// susieR's constructor accepts the inputs whose ash setup the port refuses as unsupported
    /// (a probe on the macOS oracle, susieR 4134b03), so preparation stores nothing, and each
    /// phase gives the error and the messages of the full fit.
    #[test]
    fn refused_ash_setup_errors_in_the_phases() {
        let mut d = inputs(20, 5);
        d.x[..20].fill(0.0);
        d.xtx = (0..25)
            .map(|k| {
                if k % 5 == 0 || k / 5 == 0 {
                    0.0
                } else {
                    d.xtx[k]
                }
            })
            .collect();
        d.xty[0] = 0.0;
        let low_rank: Vec<f64> = (0..5)
            .flat_map(|j| d.x[j * 20 + 1..j * 20 + 4].iter().map(|v| v / 2.0))
            .collect();
        let (individual, ss, rss) = options(Unmappable::Ash);
        for kind in ["individual", "ss", "rss_without_n", "rss_low_rank_x"] {
            let rss_case = || {
                let mut input = RssInput {
                    n: None,
                    ..rss_input(&d)
                };
                if kind == "rss_low_rank_x" {
                    input.r = None;
                    input.x = Some(Matrix::new(3, 5, &low_rank[..], None).unwrap());
                    input.n = Some(RNum::Dbl(20.0).into());
                }
                input
            };
            let mut log = Vec::new();
            let data = match kind {
                "individual" => {
                    let x = Matrix::new(d.n, d.p, d.x.as_slice(), None).unwrap();
                    let y = Vector::new(d.y.as_slice());
                    let built =
                        individual_data_constructor::<Binary64>(x, y, &individual, &mut log);
                    let built = built.unwrap();
                    PreparedData::Individual(Constructed {
                        data: built.data.into_owned(),
                        params: built.params,
                    })
                }
                "ss" => {
                    let xtx = Matrix::new(d.p, d.p, d.xtx.as_slice(), None).unwrap();
                    let n = RNum::Dbl(d.n as f64).into();
                    let xty = Vector::new(&d.xty[..]);
                    let built =
                        sufficient_stats_constructor::<Binary64>(xtx, xty, d.yty, n, &ss, &mut log);
                    let built = built.unwrap();
                    PreparedData::Sufficient(Constructed {
                        data: built.data.into_owned(),
                        params: built.params,
                    })
                }
                _ => {
                    let built = summary_stats_constructor::<Binary64>(rss_case(), &rss, &mut log);
                    let built = built.unwrap();
                    PreparedData::Rss(Constructed {
                        data: built.data.into_owned(),
                        params: built.params,
                    })
                }
            };
            let before = log.clone();
            let prepared = PreparedFit::new::<Binary64>(data, &mut log).unwrap();
            assert!(prepared.configured.is_none(), "{kind}");
            assert_eq!(log, before, "{kind}");

            let mut full_log = Vec::new();
            let mut rng = MersenneTwister::set_seed(1);
            let mut ctx = fit_context(&mut rng, &mut full_log);
            let full = match kind {
                "individual" => {
                    let x = Matrix::new(d.n, d.p, d.x.as_slice(), None).unwrap();
                    susie::<Binary64>(x, Vector::new(d.y.as_slice()), &individual, &mut ctx)
                }
                "ss" => {
                    let xtx = Matrix::new(d.p, d.p, d.xtx.as_slice(), None).unwrap();
                    let n = RNum::Dbl(d.n as f64).into();
                    susie_ss::<Binary64>(xtx, Vector::new(&d.xty[..]), d.yty, n, &ss, &mut ctx)
                }
                _ => susie_rss::<Binary64>(rss_case(), &rss, &mut ctx),
            };
            let refusal = full.expect_err("the full fit refuses");
            let reason = match kind {
                "rss_without_n" => "n = 2",
                "rss_low_rank_x" => "low-rank X",
                _ => "no variance",
            };
            assert!(
                matches!(refusal, Error::Unsupported(text) if text.contains(reason)),
                "{kind}: {refusal}"
            );
            assert_eq!(full_log, log, "{kind}");

            let mut rng = MersenneTwister::set_seed(1);
            let mut phase_log = Vec::new();
            let mut ctx = fit_context(&mut rng, &mut phase_log);
            assert_eq!(
                prepared.initialize::<Binary64>(&mut ctx).err(),
                Some(refusal.clone()),
                "{kind}"
            );
            assert_eq!(
                prepared.workhorse::<Binary64>(&mut ctx).err(),
                Some(refusal),
                "{kind}"
            );
            assert!(phase_log.is_empty(), "{kind}");
        }
    }

    /// An infinite entry of `X` stops `configure_data` in susieR's constructor with "missing
    /// value where TRUE/FALSE needed" (probe on the macOS oracle, susieR 4134b03), so
    /// preparation raises it, as the full fit does.
    #[test]
    fn ash_setup_error_of_susier_comes_from_preparation() {
        let mut d = inputs(20, 5);
        d.x[23] = f64::INFINITY;
        let (individual, _, _) = options(Unmappable::Ash);
        let x = Matrix::new(d.n, d.p, d.x.as_slice(), None).unwrap();
        let y = Vector::new(d.y.as_slice());
        let mut log = Vec::new();
        let built = individual_data_constructor::<Binary64>(x, y, &individual, &mut log).unwrap();
        let data = PreparedData::Individual(Constructed {
            data: built.data.into_owned(),
            params: built.params,
        });
        let prepared = PreparedFit::new::<Binary64>(data, &mut log).err();
        assert_eq!(prepared, Some(crate::data::messages::na_condition()));
        let mut full_log = Vec::new();
        let mut rng = MersenneTwister::set_seed(1);
        let mut ctx = fit_context(&mut rng, &mut full_log);
        let x = Matrix::new(d.n, d.p, d.x.as_slice(), None).unwrap();
        let full = susie::<Binary64>(x, Vector::new(d.y.as_slice()), &individual, &mut ctx);
        assert_eq!(full.err(), prepared);
        assert_eq!(full_log, log);
    }

    /// `ibss_finalize` keeps the count it is given. Without one it has R's `NA_integer_`, the
    /// default of its `iter`, in `niter`, in `trace$meta$niter` and in the iteration columns of
    /// the snapshot it adds. `Some(0)` stays 0.
    #[test]
    fn finalize_keeps_the_iteration_count_it_is_given() {
        use crate::fit::fields::RValue;
        let d = inputs(20, 5);
        for kind in KINDS {
            for track in [false, true] {
                for niter in [None, Some(0), Some(3)] {
                    let case = format!("{kind} track_fit {track} iter {niter:?}");
                    let mut prepared =
                        prepare::<Binary64>(kind, &d, Unmappable::None, &mut Vec::new());
                    match &mut prepared.data {
                        PreparedData::Individual(x) => x.params.track_fit = track,
                        PreparedData::Sufficient(x) => x.params.track_fit = track,
                        PreparedData::Rss(x) => x.params.track_fit = track,
                        _ => unreachable!("prepare makes these three"),
                    }
                    let mut rng = MersenneTwister::set_seed(1);
                    let mut log = Vec::new();
                    let mut ctx = fit_context(&mut rng, &mut log);
                    let mut state = prepared.initialize::<Binary64>(&mut ctx).unwrap();
                    // A first effect on variable 1, so the snapshot keeps alpha rows.
                    for (j, a) in state
                        .model
                        .alpha
                        .data_mut()
                        .iter_mut()
                        .step_by(2)
                        .enumerate()
                    {
                        *a = if j == 0 { 0.9 } else { 0.025 };
                    }
                    let fit = prepared
                        .finalize::<Binary64>(state, niter, &mut ctx)
                        .unwrap();
                    let count = niter.map(|n| n as i32);
                    assert_eq!(fit.niter, count, "{case}");
                    let fields = fit.r_fields();
                    let field = fields.iter().find(|f| f.name == "niter").expect("niter");
                    let RValue::Integer(written) = field.value else {
                        panic!("{case}: niter is not an integer");
                    };
                    assert_eq!(written, count.unwrap_or(i32::MIN), "{case}");
                    let Some(trace) = &fit.trace else {
                        assert!(!track, "{case}: no trace");
                        continue;
                    };
                    assert!(track, "{case}: a trace without track_fit");
                    assert_eq!(trace.meta.niter, count, "{case}");
                    assert_eq!(trace.iteration.len(), 1, "{case}");
                    assert_eq!(trace.effect.len(), 2, "{case}");
                    assert!(!trace.alpha.is_empty(), "{case}");
                    let mut iterations = trace
                        .alpha
                        .iter()
                        .map(|r| r.iteration)
                        .chain(trace.effect.iter().map(|r| r.iteration))
                        .chain(trace.iteration.iter().map(|r| r.iteration));
                    assert!(iterations.all(|i| i == count), "{case}");
                }
            }
        }
    }

    /// `ibss_finalize` straight after `ibss_initialize`, before any update has fitted `theta`. In
    /// a probe on the macOS oracle (susieR 4134b03) the fit has these fields, with no `ash_pi`,
    /// `tau2` 0 and `theta` all zeros, for `"ash"` and, without the slot prior's fields,
    /// `"ash_filter_archived"`, and no `elbo`.
    #[test]
    fn ash_finalize_before_any_update_has_the_fields_of_susier() {
        let head = "alpha mu mu2 V KL lbf lbf_variable sigma2 pi tau2 theta null_index";
        let d = inputs(20, 5);
        for unmappable in ASH {
            for kind in KINDS {
                let prepared = prepare::<Binary64>(kind, &d, unmappable, &mut Vec::new());
                let mut rng = MersenneTwister::set_seed(1);
                let mut log = Vec::new();
                let mut ctx = fit_context(&mut rng, &mut log);
                let state = prepared.initialize::<Binary64>(&mut ctx).unwrap();
                let fit = prepared
                    .finalize::<Binary64>(state, None, &mut ctx)
                    .unwrap();
                let names: Vec<&str> = fit.r_fields().iter().map(|f| f.name).collect();
                let fitted = if kind == "individual" { "Xr" } else { "XtXr" };
                let slot = unmappable == Unmappable::Ash;
                let tail = [
                    fitted,
                    "converged",
                    if slot { "slot_weights" } else { "" },
                    "niter",
                    "X_column_scale_factors",
                    "intercept",
                    if kind == "individual" { "fitted" } else { "" },
                    "sets",
                    "pip",
                    if slot {
                        "c_hat C_hat a_beta b_beta"
                    } else {
                        ""
                    },
                ]
                .join(" ");
                let expected = format!("{head} {tail}");
                let expected: Vec<&str> = expected.split_whitespace().collect();
                assert_eq!(names, expected, "{kind} {unmappable:?}");
                let ash = fit.unmappable.ash().expect("an ash fit");
                assert_eq!(ash.tau2.to_bits(), 0, "{kind} {unmappable:?}");
                assert!(ash.theta.iter().all(|t| t.to_bits() == 0), "{kind}");
                assert_eq!(ash.theta.len(), d.p, "{kind}");
            }
        }
    }
}
