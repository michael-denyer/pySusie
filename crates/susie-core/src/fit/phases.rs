//! Prepared inputs and independently callable phases of the existing IBSS workhorse.
//!
//! Derived from: susieR 4134b03 `R/iterative_bayesian_stepwise_selection.R`
//! (`ibss_initialize`, `ibss_finalize`) and `R/model_methods.R` (`get_objective`).

use std::borrow::Cow;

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

/// The prepared data with what `configure_data` adds for `unmappable_effects = "inf"`: the
/// eigendecomposition every phase reads, built once here as susieR's constructor builds it.
#[derive(Clone)]
pub struct PreparedFit {
    data: PreparedData,
    inf: Option<Eigen>,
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
                let $unmappable = match &prepared.inf {
                    Some(eigen) => UnmappableSetup::Inf(Cow::Borrowed(eigen)),
                    None => individual_unmappable::<P>($data, $params, $log)?,
                };
                $body
            }
            PreparedData::Sufficient(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = match &prepared.inf {
                    Some(eigen) => UnmappableSetup::Inf(Cow::Borrowed(eigen)),
                    None => ss_unmappable::<P>($data, $params, $log)?,
                };
                $body
            }
            PreparedData::Rss(Constructed {
                data: $data,
                params: $params,
            }) => {
                let $unmappable = match &prepared.inf {
                    Some(eigen) => UnmappableSetup::Inf(Cow::Borrowed(eigen)),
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

impl PreparedFit {
    /// Adds the `inf` eigendecomposition, logging the rank warning of a pivoted Cholesky here,
    /// where `configure_data` in susieR's constructor gives it, and in no phase
    /// (`tests::inf_rank_warning_comes_from_preparation_alone`). With NIG on sufficient
    /// statistics, which `ss_unmappable` refuses when a phase runs, it builds nothing.
    pub fn new<P: OracleProfile>(
        data: PreparedData,
        log: &mut Vec<crate::data::Message>,
    ) -> Result<Self, Error> {
        let params = match &data {
            PreparedData::Individual(x) => &x.params,
            PreparedData::Sufficient(x) => &x.params,
            PreparedData::Rss(x) => &x.params,
            PreparedData::Lambda(_) | PreparedData::Trend(_) => {
                return Ok(PreparedFit { data, inf: None });
            }
        };
        let ss_inf = params.unmappable_effects == Unmappable::Inf
            && params.estimate_residual_method != ResidualMethod::Nig;
        let inf = match &data {
            PreparedData::Individual(x) if x.params.unmappable_effects == Unmappable::Inf => {
                Some(Eigen::of_individual::<P>(&x.data)?)
            }
            PreparedData::Sufficient(x) if ss_inf => Some(Eigen::of_ss::<P>(&x.data, log)?),
            PreparedData::Rss(x) if ss_inf => Some(Eigen::of_ss::<P>(&x.data.ss, log)?),
            _ => None,
        };
        Ok(PreparedFit { data, inf })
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
    use crate::rmath::profile::Host as P;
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

    fn options() -> (IndividualOptions, SsOptions, RssOptions) {
        let mut individual = IndividualOptions::default();
        let mut ss = SsOptions::default();
        let mut rss = RssOptions::default();
        for common in [&mut individual.common, &mut ss.common, &mut rss.common] {
            common.l = Some(2.0);
            common.unmappable_effects = Unmappable::Inf;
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

    fn prepare(kind: &str, d: &Inputs, log: &mut Vec<Message>) -> PreparedFit {
        let (individual, ss, rss) = options();
        let data = match kind {
            "individual" => {
                let x = Matrix::new(d.n, d.p, d.x.as_slice(), None)
                    .unwrap()
                    .into_owned();
                let y = Vector::new(d.y.as_slice()).into_owned();
                PreparedData::Individual(
                    individual_data_constructor::<P>(x, y, &individual, log).unwrap(),
                )
            }
            "ss" => {
                let xtx = Matrix::new(d.p, d.p, d.xtx.as_slice(), None)
                    .unwrap()
                    .into_owned();
                let xty = Vector::new(&d.xty[..]);
                let n = RNum::Dbl(d.n as f64).into();
                PreparedData::Sufficient(
                    sufficient_stats_constructor::<P>(xtx, xty, d.yty, n, &ss, log).unwrap(),
                )
            }
            _ => {
                let built = summary_stats_constructor::<P>(rss_input(d), &rss, log).unwrap();
                PreparedData::Rss(Constructed {
                    data: built.data.into_owned(),
                    params: built.params,
                })
            }
        };
        PreparedFit::new::<P>(data, log).unwrap()
    }

    /// The full fit through `susie`, `susie_ss` or `susie_rss`, with its log.
    fn full_fit(kind: &str, d: &Inputs) -> (Vec<Message>, String) {
        let (individual, ss, rss) = options();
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
                susie::<P>(x, Vector::new(d.y.as_slice()), &individual, &mut ctx)
            }
            "ss" => {
                let xtx = Matrix::new(d.p, d.p, d.xtx.as_slice(), None).unwrap();
                let n = RNum::Dbl(d.n as f64).into();
                susie_ss::<P>(xtx, Vector::new(&d.xty[..]), d.yty, n, &ss, &mut ctx)
            }
            _ => susie_rss::<P>(rss_input(d), &rss, &mut ctx),
        }
        .unwrap();
        (log, format!("{fit:?}"))
    }

    /// Every phase in the order of the Python API, with the log of each call and the debug form
    /// of what it returned, which tells apart any two different `f64`.
    fn phases(prepared: &PreparedFit) -> Vec<(Vec<Message>, String)> {
        let mut rng = MersenneTwister::set_seed(1);
        let mut calls = Vec::new();
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        let state = prepared.initialize::<P>(&mut ctx).unwrap();
        calls.push((std::mem::take(ctx.log), format!("{:?}", state.model)));
        for _ in 0..2 {
            let objective = prepared.objective::<P>(&state, ctx.log).unwrap();
            calls.push((
                std::mem::take(ctx.log),
                format!("{:?}", objective.to_bits()),
            ));
        }
        let fit = prepared.finalize::<P>(state, 0, &mut ctx).unwrap();
        calls.push((std::mem::take(ctx.log), format!("{fit:?}")));
        let fit = prepared.workhorse::<P>(&mut ctx).unwrap();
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
                let prepared = prepare(kind, &d, &mut log);
                assert_eq!(rank_warnings(&log), warns, "{kind} {n}x{p}");
                if warns == 1 {
                    assert_eq!(
                        log.last(),
                        Some(&Message::r_warning(RANK_DEFICIENT)),
                        "{kind}"
                    );
                }
                let counts: Vec<usize> = phases(&prepared)
                    .iter()
                    .map(|(log, _)| rank_warnings(log))
                    .collect();
                assert_eq!(counts, [0; 5], "{kind} {n}x{p}");
                assert_eq!(
                    rank_warnings(&full_fit(kind, &d).0),
                    warns,
                    "{kind} {n}x{p}"
                );
            }
        }
    }

    /// A prepared fit without its stored decomposition builds it in every phase, as each phase
    /// did before the decomposition was stored. Both give the same bits and, rank warnings aside,
    /// the same messages in the same order. The prepared workhorse is the full fit.
    #[test]
    fn stored_inf_decomposition_changes_no_phase_output() {
        for (n, p) in [(5, 10), (20, 5)] {
            let d = inputs(n, p);
            for kind in KINDS {
                let prepared = prepare(kind, &d, &mut Vec::new());
                assert!(prepared.inf.is_some(), "{kind}");
                let rebuilt = PreparedFit {
                    data: prepared.data.clone(),
                    inf: None,
                };
                let stored = phases(&prepared);
                let without = phases(&rebuilt);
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
                assert_eq!(stored[4].1, full_fit(kind, &d).1, "{kind} {n}x{p}");
            }
        }
    }

    /// `cleanup_model.ss` drops `omega_var` and `XtOmegay` from sufficient-statistics fits, and
    /// individual data keeps them.
    #[test]
    fn finalize_keeps_omega_on_individual_data_alone() {
        let d = inputs(5, 10);
        for kind in KINDS {
            let prepared = prepare(kind, &d, &mut Vec::new());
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
                prepared.finalize::<P>(state, 0, &mut ctx).unwrap(),
                prepared.workhorse::<P>(&mut ctx).unwrap(),
            ] {
                let inf = fit.unmappable.inf().expect("an inf fit");
                let kept = kind == "individual";
                assert_eq!(inf.omega_var.is_some(), kept, "{kind}");
                assert_eq!(inf.xt_omega_y.is_some(), kept, "{kind}");
            }
        }
    }
}
