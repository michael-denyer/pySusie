//! Runs the calls of PR9k: `mr.ash`, `mr.ash.rss`, the getters of a `mr.ash` fit and the three
//! orderings, and susieR's compiled `caisa_cpp`, `mr_ash_rss_cpp` and `random_order` directly
//! on the port's kernels. A call the oracle ran in a fresh R process starts a fresh
//! [`ArmaRng`].

use parity::{Node, Value};
use susie_core::data::RNum;
use susie_core::data::messages::{Error, Message};
use susie_core::fit::finalize::post_error;
use susie_core::mrash::caisa::{CaisaInput, Order, SigmaUpdate, caisa};
use susie_core::mrash::rss::{RssInput, RssOutput, mr_ash_rss_cpp};
use susie_core::mrash::{
    self, MrAshFit, MrAshOptions, MrAshRssOptions, UpdateOrder, absolute_order, check_arguments,
    coef, get_full_posterior_with_messages, path_order, predict, univar_order,
};
use susie_core::post::outcome::RArg;
use susie_core::post::predict::PredictType;
use susie_core::rmath::arma::rng::ArmaRng;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::matprod::Operand;
use susie_core::rmath::profile::OracleProfile;

use super::{Run, i32s};
use crate::support::ctor_golden::{Inputs, f64n, f64s, list, null, rnum, with_attrs};

/// A call of PR9k.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// `susieR:::caisa_cpp(...)`.
    Caisa,
    /// `susieR:::mr_ash_rss_cpp(...)`.
    RssCpp,
    /// The oracle's `random_order_fresh(p, numiter, burn)`.
    RandomOrderFresh,
    /// `mr.ash(...)`.
    MrAsh,
    /// The oracle's `mr_ash_fresh(..., arma_burn)`: `mr.ash` in a fresh R process.
    MrAshFresh,
    /// `mr_ash_coef_case(...)`: a fit, then `coef`.
    Coef,
    /// `mr_ash_predict_case(newx, type, ...)`.
    Predict,
    /// `mr_ash_full_posterior_case(...)`: a fit, then `get.full.posterior`.
    FullPosterior,
    UnivarOrder,
    AbsoluteOrder,
    PathOrder,
    /// `mr.ash.rss(...)`.
    MrAshRss,
}

impl Call {
    pub fn of_name(name: &str) -> Option<Call> {
        Some(match name {
            "susieR:::caisa_cpp" => Call::Caisa,
            "susieR:::mr_ash_rss_cpp" => Call::RssCpp,
            "random_order_fresh" => Call::RandomOrderFresh,
            "mr.ash" => Call::MrAsh,
            "mr_ash_fresh" => Call::MrAshFresh,
            "mr_ash_coef_case" => Call::Coef,
            "mr_ash_predict_case" => Call::Predict,
            "mr_ash_full_posterior_case" => Call::FullPosterior,
            "univar.order" => Call::UnivarOrder,
            "absolute.order" => Call::AbsoluteOrder,
            "path.order" => Call::PathOrder,
            "mr.ash.rss" => Call::MrAshRss,
            _ => return None,
        })
    }
}

/// A number argument, double or integer.
fn number(inp: &mut Inputs<'_>, name: &str) -> Option<f64> {
    inp.take(name).map(|n| match rnum(n) {
        RNum::Dbl(v) => v,
        RNum::Int(v) => f64::from(v),
    })
}

/// A numeric vector argument, double or integer, or `None` for `NULL` or a missing argument.
fn numbers(inp: &mut Inputs<'_>, name: &str) -> Option<Vec<f64>> {
    let node = inp.take(name)?;
    match &node.value {
        Value::Null => None,
        Value::F64 { data, .. } => Some(data.clone()),
        Value::I32 { data, .. } => Some(data.iter().map(|&v| f64::from(v)).collect()),
        other => panic!("{name}: expected numbers, got {}", other.kind()),
    }
}

/// An `nrow` by `ncol` matrix of doubles.
fn mat_node(nrow: usize, ncol: usize, data: &[f64]) -> Node {
    Node::new(Value::F64 {
        shape: vec![nrow, ncol],
        data: data.to_vec(),
    })
}

fn doubles<'n>(inp: &mut Inputs<'n>, name: &str) -> &'n [f64] {
    match &inp.take(name).unwrap_or_else(|| panic!("{name}")).value {
        Value::F64 { data, .. } => data,
        other => panic!("{name}: expected doubles, got {}", other.kind()),
    }
}

fn matrix<'n>(inp: &mut Inputs<'n>, name: &str) -> MatRef<'n> {
    match &inp.take(name).unwrap_or_else(|| panic!("{name}")).value {
        Value::F64 { shape, data } if shape.len() == 2 => {
            MatRef::new(shape[0], shape[1], data).expect("the shape fits the data")
        }
        other => panic!("{name}: expected a matrix, got {}", other.kind()),
    }
}

fn int(inp: &mut Inputs<'_>, name: &str) -> i32 {
    match &inp.take(name).unwrap_or_else(|| panic!("{name}")).value {
        Value::I32 { data, .. } if data.len() == 1 => data[0],
        other => panic!("{name}: expected one integer, got {}", other.kind()),
    }
}

fn ints(node: &Node) -> &[i32] {
    match &node.value {
        Value::I32 { data, .. } => data,
        other => panic!("expected integers, got {}", other.kind()),
    }
}

/// A fresh R process's generator, after the `random_order(p, numiter)` calls listed under
/// `name` that the process made first.
fn burned_rng(inp: &mut Inputs<'_>, name: &str) -> ArmaRng {
    let mut rng = ArmaRng::new();
    if let Some(burn) = inp.take(name) {
        let Value::List(calls) = &burn.value else {
            panic!("{name} is not a list")
        };
        for call in &calls.items {
            let pair = ints(call);
            rng.random_order(pair[0] as usize, pair[1] as usize);
        }
    }
    rng
}

pub fn run<P: OracleProfile>(call: Call, inputs: &Node) -> Run {
    // The compiled kernels behind mr.ash, which a profile without a stable Armadillo reference
    // refuses with it.
    if matches!(call, Call::Caisa | Call::RssCpp | Call::RandomOrderFresh)
        && let Err(e) = susie_core::mrash::refuse_unstable_armadillo::<P>()
    {
        return Run::from_error(&e, Vec::new());
    }
    let mut inp = Inputs::new(inputs);
    let output = match call {
        Call::MrAsh
        | Call::MrAshFresh
        | Call::Coef
        | Call::Predict
        | Call::FullPosterior
        | Call::UnivarOrder
        | Call::AbsoluteOrder
        | Call::PathOrder
        | Call::MrAshRss => {
            let mut messages = Vec::new();
            let result = run_r_level::<P>(call, &mut inp, &mut messages);
            inp.done();
            return Run::from_result(result, messages);
        }
        Call::Caisa => run_caisa::<P>(&mut inp),
        Call::RssCpp => run_rss_cpp::<P>(&mut inp),
        Call::RandomOrderFresh => {
            let p = int(&mut inp, "p") as usize;
            let numiter = int(&mut inp, "numiter") as usize;
            let mut rng = burned_rng(&mut inp, "burn");
            let order: Vec<i32> = rng
                .random_order(p, numiter)
                .into_iter()
                .map(|j| j as i32)
                .collect();
            i32s(order)
        }
    };
    inp.done();
    Run::ok(output)
}

fn run_caisa<P: OracleProfile>(inp: &mut Inputs<'_>) -> Node {
    let x = matrix(inp, "X");
    let order: Vec<usize> = ints(inp.take("o_r").expect("o_r"))
        .iter()
        .map(|&j| j as usize)
        .collect();
    let input = CaisaInput {
        x,
        w: doubles(inp, "w"),
        sa2: doubles(inp, "sa2"),
        pi: doubles(inp, "pi_init"),
        beta: doubles(inp, "beta_init"),
        r: doubles(inp, "r_init"),
        sigma2: inp.f64("sigma2").expect("sigma2"),
        order: Order::Listed(&order),
        max_iter: int(inp, "maxiter") as usize,
        min_iter: i64::from(int(inp, "miniter")),
        convtol: inp.f64("convtol").expect("convtol"),
        epstol: inp.f64("epstol").expect("epstol"),
        method_q: match inp.str("method_q").expect("method_q").as_str() {
            "sigma_dep_q" => SigmaUpdate::DependentQ,
            "sigma_indep_q" => SigmaUpdate::IndependentQ,
            other => panic!("method_q = {other}"),
        },
        update_pi: inp.lgl("updatepi").expect("updatepi"),
        update_sigma: inp.lgl("updatesigma").expect("updatesigma"),
    };
    assert_eq!(inp.lgl("verbose"), Some(false), "the cases run quietly");
    let out = caisa::<P>(&input).expect("caisa_cpp returned a fit");
    list(vec![
        ("beta", f64s(&out.beta)),
        ("sigma2", f64n(out.sigma2)),
        ("pi", f64s(&out.pi)),
        ("iter", i32s(vec![out.iter as i32])),
        ("varobj", f64s(&out.varobj)),
    ])
}

fn run_rss_cpp<P: OracleProfile>(inp: &mut Inputs<'_>) -> Node {
    doubles(inp, "bhat");
    let input = RssInput {
        shat: doubles(inp, "shat"),
        z: doubles(inp, "z"),
        r: matrix(inp, "R"),
        var_y: inp.f64("var_y").expect("var_y"),
        n: int(inp, "n"),
        sigma2_e: inp.f64("sigma2_e").expect("sigma2_e"),
        s0: doubles(inp, "s0"),
        w0: doubles(inp, "w0"),
        mu1_init: doubles(inp, "mu1_init"),
        tol: inp.f64("tol").expect("tol"),
        max_iter: int(inp, "max_iter") as usize,
        update_w0: inp.lgl("update_w0").expect("update_w0"),
        update_sigma: inp.lgl("update_sigma").expect("update_sigma"),
        compute_elbo: inp.lgl("compute_ELBO").expect("compute_ELBO"),
        standardize: inp.lgl("standardize").expect("standardize"),
    };
    let out = mr_ash_rss_cpp::<P>(&input).expect("mr_ash_rss_cpp returned a fit");
    rss_node(&out, false)
}

/// The R-level calls, each returning R's value or R's error.
fn run_r_level<P: OracleProfile>(
    call: Call,
    inp: &mut Inputs<'_>,
    log: &mut Vec<Message>,
) -> Result<Node, Error> {
    match call {
        Call::UnivarOrder => {
            let x = matrix(inp, "X");
            let y = doubles(inp, "y");
            Ok(one_based(&univar_order::<P>(x, y)?))
        }
        Call::AbsoluteOrder => Ok(one_based(&absolute_order(doubles(inp, "beta")))),
        Call::PathOrder => {
            // `list(coefficients = bp)`, which `coef()` reads.
            let fit = inp.take("fit").expect("fit");
            let coefficients = fit.get("coefficients").expect("coefficients");
            let Value::F64 { shape, data } = &coefficients.value else {
                panic!("coefficients are not doubles")
            };
            let m = if shape.len() == 2 {
                MatRef::new(shape[0], shape[1], data).expect("the shape fits")
            } else {
                MatRef::new(data.len(), 1, data).expect("a vector")
            };
            Ok(one_based(&path_order(m)?))
        }
        Call::MrAshRss => mr_ash_rss_case::<P>(inp),
        Call::Predict => {
            let newx = inp.take("newx");
            let kind = inp
                .take("type")
                .map_or(RArg::Null, crate::support::ctor_golden::node_r_arg);
            let fit = fit_mr_ash::<P>(inp, None, log)?;
            let kind = PredictType::matched(&kind, newx.is_some()).map_err(post_error)?;
            if kind == PredictType::Coefficients {
                return Ok(f64s(&coef(&fit)));
            }
            let newx = newx.map(|n| match &n.value {
                Value::F64 { shape, data } if shape.len() == 2 => {
                    Operand::Matrix(MatRef::new(shape[0], shape[1], data).expect("the shape fits"))
                }
                other => panic!("newx: expected a matrix, got {}", other.kind()),
            });
            Ok(predict::<P>(fit.intercept, &fit.beta, newx)?.map_or_else(null, |v| f64s(&v)))
        }
        Call::Coef => Ok(f64s(&coef(&fit_mr_ash::<P>(inp, None, log)?))),
        Call::FullPosterior => {
            let fit = fit_mr_ash::<P>(inp, None, log)?;
            let post = get_full_posterior_with_messages::<P>(&fit.posterior_parts(), log)?;
            let (p, k) = (post.phi.nrow(), post.phi.ncol());
            Ok(list(vec![
                ("phi", mat_node(p, k, post.phi.data())),
                ("m", mat_node(p, k, post.m.data())),
                ("s2", mat_node(p, k, post.s2.data())),
            ]))
        }
        Call::MrAsh => Ok(fit_node(&fit_mr_ash::<P>(inp, None, log)?)),
        Call::MrAshFresh => {
            let mut rng = burned_rng(inp, "arma_burn");
            Ok(fit_node(&fit_mr_ash::<P>(inp, Some(&mut rng), log)?))
        }
        _ => unreachable!("not an R-level call"),
    }
}

fn one_based(order: &[usize]) -> Node {
    i32s(order.iter().map(|&j| j as i32 + 1).collect())
}

/// `mr.ash(X, y, ...)` from the call's arguments.
fn fit_mr_ash<P: OracleProfile>(
    inp: &mut Inputs<'_>,
    rng: Option<&mut ArmaRng>,
    log: &mut Vec<Message>,
) -> Result<MrAshFit, Error> {
    let x = matrix(inp, "X");
    let y = doubles(inp, "y");
    let sa2 = numbers(inp, "sa2");
    let z_given = inp
        .take("Z")
        .is_some_and(|z| !matches!(z.value, Value::Null));
    let method_q = inp
        .str("method_q")
        .unwrap_or_else(|| "sigma_dep_q".to_string());
    let method_g = inp.str("method_g").unwrap_or_else(|| "caisa".to_string());
    // `verbose` prints through Rprintf, which the oracle does not record.
    inp.lgl("verbose");
    let beta_init = numbers(inp, "beta.init");
    let pi = numbers(inp, "pi");
    let order_node = inp.take("update.order");
    let listed: Vec<f64>;
    let mut fallback_rng;
    let update_order = match order_node.map(|n| &n.value) {
        None | Some(Value::Null) => UpdateOrder::Sequential,
        Some(Value::Str { values, .. }) => {
            assert_eq!(values, &[Some("random".to_string())], "update.order");
            let rng = match rng {
                Some(rng) => rng,
                None => {
                    fallback_rng = ArmaRng::new();
                    &mut fallback_rng
                }
            };
            UpdateOrder::Random(rng)
        }
        Some(Value::F64 { data, .. }) => UpdateOrder::Listed(data),
        Some(Value::I32 { data, .. }) => {
            listed = data.iter().map(|&v| f64::from(v)).collect();
            UpdateOrder::Listed(&listed)
        }
        Some(other) => panic!("update.order: {}", other.kind()),
    };
    let mut opts = MrAshOptions {
        sa2: sa2.as_deref(),
        beta_init: beta_init.as_deref(),
        pi: pi.as_deref(),
        update_order,
        ..MrAshOptions::default()
    };
    if let Some(v) = number(inp, "max.iter") {
        opts.max_iter = v;
    }
    if let Some(v) = number(inp, "min.iter") {
        opts.min_iter = v;
    }
    if let Some(v) = inp.lgl("update.pi") {
        opts.update_pi = v;
    }
    if let Some(v) = inp.lgl("update.sigma2") {
        opts.update_sigma2 = v;
    }
    opts.sigma2 = number(inp, "sigma2");
    if let Some(v) = inp.lgl("standardize") {
        opts.standardize = v;
    }
    if let Some(v) = inp.lgl("intercept") {
        opts.intercept = v;
    }
    if let Some(tol) = inp.take("tol") {
        let Value::List(items) = &tol.value else {
            panic!("tol is not a list")
        };
        let names = items.names.as_ref().expect("tol is named");
        for (name, item) in names.iter().zip(&items.items) {
            let v = match &item.value {
                Value::F64 { data, .. } if data.len() == 1 => data[0],
                other => panic!("tol: expected one double, got {}", other.kind()),
            };
            match name.as_deref() {
                Some("epstol") => opts.epstol = v,
                Some("convtol") => opts.convtol = v,
                other => panic!("tol has {other:?}"),
            }
        }
    }
    // Every argument is read before the checks, which stop at the first failure.
    opts.method_q = check_arguments(sa2.as_deref(), z_given, &method_q, &method_g)?;
    mrash::mr_ash::<P>(x, y, &mut opts, log)
}

/// A `mr.ash` fit as R lays it out: class `c("mr.ash", "list")`.
fn fit_node(fit: &MrAshFit) -> Node {
    let d = &fit.data;
    let (n, p) = (d.x.nrow(), d.x.ncol());
    let mut x_attrs = Vec::new();
    if let Some(center) = &d.center {
        x_attrs.push(("scaled:center", f64s(center)));
    }
    if let Some(scale) = &d.scale {
        x_attrs.push(("scaled:scale", f64s(scale)));
    }
    let (z, ztzi_zx) = if d.has_z {
        (mat_node(n, 1, &vec![1.0; n]), mat_node(1, p, &d.ztzi_zx))
    } else {
        (null(), f64s(&d.ztzi_zx))
    };
    let data = list(vec![
        ("X", with_attrs(mat_node(n, p, d.x.data()), x_attrs)),
        ("y", f64s(&d.y)),
        ("Z", z),
        ("ZtZiZX", ztzi_zx),
        ("ZtZiZy", f64n(d.ztzi_zy)),
        ("w", f64s(&d.w)),
        ("sa2", f64s(&d.sa2)),
    ]);
    let class = Node::new(Value::Str {
        shape: vec![2],
        values: vec![Some("mr.ash".to_string()), Some("list".to_string())],
    });
    with_attrs(
        list(vec![
            ("beta", f64s(&fit.beta)),
            ("sigma2", f64n(fit.sigma2)),
            ("pi", f64s(&fit.pi)),
            ("iter", i32s(vec![fit.iter as i32])),
            ("varobj", f64s(&fit.varobj)),
            ("intercept", f64n(fit.intercept)),
            ("data", data),
            ("update.order", i32s(fit.update_order.to_vec())),
        ]),
        vec![("class", class)],
    )
}

fn mr_ash_rss_case<P: OracleProfile>(inp: &mut Inputs<'_>) -> Result<Node, Error> {
    let bhat = doubles(inp, "bhat");
    let shat = doubles(inp, "shat");
    let r = matrix(inp, "R");
    let var_y = match inp.take("var_y").map(|n| &n.value) {
        None | Some(Value::Null) => None,
        Some(Value::F64 { data, .. }) if data.len() == 1 => Some(data[0]),
        Some(other) => panic!("var_y: {}", other.kind()),
    };
    let n = number(inp, "n").expect("n");
    let s0 = doubles(inp, "s0");
    let w0 = doubles(inp, "w0");
    let mu1_init = numbers(inp, "mu1_init");
    let z = numbers(inp, "z");
    let mut opts = MrAshRssOptions {
        sigma2_e: number(inp, "sigma2_e"),
        mu1_init: mu1_init.as_deref(),
        z: z.as_deref(),
        ..MrAshRssOptions::default()
    };
    if let Some(v) = number(inp, "tol") {
        opts.tol = v;
    }
    if let Some(v) = number(inp, "max_iter") {
        opts.max_iter = v;
    }
    if let Some(v) = inp.lgl("update_w0") {
        opts.update_w0 = v;
    }
    if let Some(v) = inp.lgl("update_sigma") {
        opts.update_sigma = v;
    }
    if let Some(v) = inp.lgl("compute_ELBO") {
        opts.compute_elbo = v;
    }
    if let Some(v) = inp.lgl("standardize") {
        opts.standardize = v;
    }
    let out = mrash::mr_ash_rss::<P>(bhat, shat, r, var_y, n, s0, w0, &opts)?;
    Ok(rss_node(&out, true))
}

/// `mr_ash_rss_cpp`'s list in the order its `std::unordered_map` yields the keys; with
/// `wrapped`, as `mr.ash.rss` leaves it: `iter` an integer, `varobj` a plain vector, and `beta`,
/// `sigma2` and `pi` added.
fn rss_node(out: &RssOutput, wrapped: bool) -> Node {
    let p = out.mu1.len();
    let k = out.w0.len();
    let (varobj, iter) = if wrapped {
        (f64s(&out.varobj), i32s(vec![out.iter as i32]))
    } else {
        (
            mat_node(out.varobj.len(), 1, &out.varobj),
            mat_node(1, 1, &[out.iter as f64]),
        )
    };
    let mut fields = vec![
        ("varobj", varobj),
        ("iter", iter),
        ("ELBO", mat_node(1, 1, &[out.elbo])),
        ("w0", mat_node(k, 1, &out.w0)),
        ("sigma2_e", mat_node(1, 1, &[out.sigma2_e])),
        ("w1", mat_node(p, k, out.w1.data())),
        ("sigma2_1", mat_node(p, 1, &out.sigma2_1)),
        ("mu1", mat_node(p, 1, &out.mu1)),
    ];
    if wrapped {
        fields.push(("beta", f64s(&out.mu1)));
        fields.push(("sigma2", f64n(out.sigma2_e)));
        fields.push(("pi", f64s(&out.w0)));
    }
    list(fields)
}
