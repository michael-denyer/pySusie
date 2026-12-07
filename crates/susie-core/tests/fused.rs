//! Every fused site of the macOS arm64 profile against the macOS oracle, on the committed cases
//! `oracle/macos/fused.R` writes to `tests/fixtures/macos/kernels/kernels-fused`.
//!
//! Every kernel takes its profile as a parameter; a control runs each kernel unfused as well and
//! requires a mismatch, so a case that cannot tell the two forms apart fails.
#![cfg(all(target_arch = "aarch64", target_os = "macos", not(kani)))]

use susie_core::rmath::brent::optim_brent;
use susie_core::rmath::dnorm::dnorm;
use susie_core::rmath::gamma::{digamma, gammafn, lbeta, lgammafn};
use susie_core::rmath::lapack::backsolve;
use susie_core::rmath::linpack::lm_fit;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::matprod::{Operand, Product, product};
use susie_core::rmath::pnorm::pnorm5;
use susie_core::rmath::profile::{
    Aarch64Darwin as P, Binary64, FusedSite, NanPropagation, OracleProfile,
};
use susie_core::rmath::qnorm::qnorm5;
use susie_core::rmath::random::rnorm;
use susie_core::rmath::reduce::var;
use susie_core::rmath::rng::MersenneTwister;
use susie_core::rmath::sparse::Csc;
use susie_test_harness::common::{Case, KernelNode, Node, Report, macos_fixture_cases, same_f64};

fn case(id: &str) -> Case {
    macos_fixture_cases("fused")
        .into_iter()
        .find(|c| c.case_id == id)
        .unwrap_or_else(|| panic!("no case {id}"))
}

fn matrix(node: &Node) -> MatRef<'_> {
    let s = node.dims();
    MatRef::new(s[0], s[1], node.f64s()).expect("a matrix")
}

/// `product` on one thread, through `Q`.
fn product_data<Q: OracleProfile>(op: Product, x: Operand<'_>, y: Option<Operand<'_>>) -> Vec<f64> {
    product::<Q>(op, x, y, 1)
        .expect("conformable")
        .z
        .data()
        .to_vec()
}

fn differing(got: &[f64], want: &[f64]) -> usize {
    got.iter()
        .zip(want)
        .filter(|(g, w)| !same_f64(**g, **w))
        .count()
}

/// The macOS profile with simple_crossprod's vectorized body fused like its remainder.
struct NoBlocks;
impl OracleProfile for NoBlocks {
    type LongDouble = f64;
    const FUSED_SITES: &'static [FusedSite] = &[FusedSite::SimpleMatprod];
    const NAN_PROPAGATION: NanPropagation = <P as OracleProfile>::NAN_PROPAGATION;
}

fn brent_runs<Q: OracleProfile>(c: &Case) -> (Vec<i32>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let params = c.inputs.req("params");
    let k = params.dims()[0];
    let pm = params.f64s();
    let tol = c.inputs.req("tol").f64s();
    let (mut n, mut xs, mut par, mut value) = (vec![], vec![], vec![], vec![]);
    for i in 0..k {
        let row: Vec<f64> = (0..4).map(|j| pm[i + j * k]).collect();
        let mut seen = Vec::new();
        let f = |x: f64| {
            seen.push(x);
            row[1] * ((x - row[0]) * (x - row[0])) + row[2] * (x - row[3]).abs()
        };
        let res = optim_brent::<Q>(f, -30.0, 15.0, tol[i]).expect("valid arguments");
        n.push(seen.len() as i32);
        xs.extend(seen);
        par.push(res.argmin);
        value.push(res.objective);
    }
    (n, xs, par, value)
}

#[test]
fn fused_brent_matches_the_macos_oracle() {
    let c = case("brent");
    let (n, xs, par, value) = brent_runs::<P>(&c);
    let mut r = Report::default();
    r.i32s(&c.case_id, "n", &n, &c.output.req("n").i32s());
    r.f64s(&c.case_id, "xs", &xs, c.output.req("xs").f64s());
    r.f64s(&c.case_id, "par", &par, c.output.req("par").f64s());
    r.f64s(&c.case_id, "value", &value, c.output.req("value").f64s());
    r.finish("fused Brent");
    let (_, xs_plain, ..) = brent_runs::<Binary64>(&c);
    assert!(
        xs_plain != xs,
        "the unfused Brent reproduces the case, which cannot tell them apart"
    );
}

#[test]
fn fused_dnorm_log_matches_the_macos_oracle() {
    let c = case("dnorm-log");
    let x = c.inputs.req("x").f64s();
    let (got, _) = dnorm::<P>(x, &[0.3], &[1.7], true);
    let mut r = Report::default();
    r.f64s(&c.case_id, "value", &got, c.output.f64s());
    r.finish("fused dnorm");
    let (plain, _) = dnorm::<Binary64>(x, &[0.3], &[1.7], true);
    assert!(
        differing(&plain, c.output.f64s()) > 0,
        "dnorm-log cannot tell the forms apart"
    );
}

/// The four products of the `blas` case, through `Q`.
fn blas_products<Q: OracleProfile>(c: &Case) -> Vec<(&'static str, Vec<f64>)> {
    let x = matrix(c.inputs.req("X"));
    let z = matrix(c.inputs.req("Z"));
    let y = c.inputs.req("y").f64s();
    let b = c.inputs.req("b").f64s();
    let run = product_data::<Q>;
    vec![
        (
            "Xty",
            run(
                Product::CrossProd,
                Operand::Matrix(x),
                Some(Operand::Vector(y)),
            ),
        ),
        (
            "Xb",
            run(
                Product::MatProd,
                Operand::Matrix(x),
                Some(Operand::Vector(b)),
            ),
        ),
        (
            "XZ",
            run(
                Product::MatProd,
                Operand::Matrix(x),
                Some(Operand::Matrix(z)),
            ),
        ),
        ("XtX", run(Product::CrossProd, Operand::Matrix(x), None)),
    ]
}

#[test]
fn fused_reference_blas_matches_the_macos_oracle() {
    let c = case("blas");
    let mut r = Report::default();
    for (field, got) in blas_products::<P>(&c) {
        r.f64s(&c.case_id, field, &got, c.output.req(field).f64s());
    }
    r.finish("fused reference BLAS");
    let missed: usize = blas_products::<Binary64>(&c)
        .iter()
        .map(|(field, got)| differing(got, c.output.req(field).f64s()))
        .sum();
    assert!(missed > 0, "the blas case cannot tell the forms apart");
}

fn simple_crossprod<Q: OracleProfile>(c: &Case) -> Vec<f64> {
    let x = matrix(c.inputs.req("X"));
    let y = c.inputs.req("Y").f64s();
    product_data::<Q>(
        Product::CrossProd,
        Operand::Matrix(x),
        Some(Operand::Vector(y)),
    )
}

#[test]
fn fused_simple_loops_match_the_macos_oracle() {
    let mut r = Report::default();
    let (mut blocks_seen, mut tail_seen) = (false, false);
    for c in macos_fixture_cases("fused") {
        let Some(n) = c.case_id.strip_prefix("simple-crossprod-") else {
            continue;
        };
        let n: usize = n.parse().expect("a length");
        let want = c.output.f64s();
        r.f64s(&c.case_id, "value", &simple_crossprod::<P>(&c), want);
        // Below 8 the loop is the scalar remainder alone; from 8 its body is unfused.
        if n >= 8 {
            blocks_seen |= differing(&simple_crossprod::<NoBlocks>(&c), want) > 0;
        }
        if !n.is_multiple_of(8) {
            tail_seen |= differing(&simple_crossprod::<Binary64>(&c), want) > 0;
        }
    }
    let c = case("simple-matprod");
    let a = matrix(c.inputs.req("A"));
    let bn = c.inputs.req("B");
    let (rows, cols) = (bn.dims()[0], bn.dims()[1]);
    let b = matrix(bn);
    let bt: Vec<f64> = (0..rows)
        .flat_map(|i| (0..cols).map(move |j| (i, j)))
        .map(|(i, j)| bn.f64s()[i + j * rows])
        .collect();
    let bt = MatRef::new(cols, rows, &bt).expect("t(B)");
    let ab = product_data::<P>(
        Product::MatProd,
        Operand::Matrix(a),
        Some(Operand::Matrix(b)),
    );
    let tab = product_data::<P>(
        Product::TCrossProd,
        Operand::Matrix(a),
        Some(Operand::Matrix(bt)),
    );
    r.f64s(&c.case_id, "AB", &ab, c.output.req("AB").f64s());
    r.f64s(&c.case_id, "tAB", &tab, c.output.req("tAB").f64s());
    r.finish("fused simple_* loops");
    assert!(blocks_seen, "no case shows simple_crossprod's unfused body");
    assert!(
        tail_seen,
        "no case shows simple_crossprod's fused remainder"
    );
}

#[test]
fn fused_profile_nan_rule_keeps_na_against_nan() {
    let c = case("nan-rule");
    let x = c.inputs.req("x").f64s();
    let y = c.inputs.req("y").f64s();
    let xm = MatRef::new(1, 3, x).expect("a row");
    fn row_times<Q: OracleProfile>(x: MatRef<'_>, y: &[f64]) -> f64 {
        product_data::<Q>(
            Product::MatProd,
            Operand::Matrix(x),
            Some(Operand::Vector(y)),
        )[0]
    }
    let got = row_times::<P>(xm, y);
    let plain = row_times::<Binary64>(xm, y);
    let want = c.output.f64s()[0];
    assert!(susie_core::rmath::is_na(want), "the oracle returns NA");
    assert!(
        same_f64(got, want),
        "the macOS profile returns {got:?}, not NA"
    );
    assert!(
        !same_f64(plain, want),
        "SSE's rule also returns NA, so the case shows nothing"
    );
}

fn variances<Q: OracleProfile>(c: &Case, na_rm: bool) -> Vec<f64> {
    let x = c.inputs.req("x").f64s();
    let mut at = 0;
    c.inputs
        .req("n")
        .i32s()
        .iter()
        .map(|&n| {
            // A vector's NA, where it has one, is part of what `lengths()` counts.
            let v = &x[at..at + n as usize];
            at += n as usize;
            var::<Q>(v, na_rm)
        })
        .collect()
}

#[test]
fn fused_cov_complete_sum_matches_the_macos_oracle() {
    let c = case("var-narm");
    let mut r = Report::default();
    r.f64s(
        &c.case_id,
        "value",
        &variances::<P>(&c, true),
        c.output.f64s(),
    );
    r.finish("fused var(na.rm = TRUE)");
    assert!(differing(&variances::<Binary64>(&c, true), c.output.f64s()) > 0);
}

#[test]
fn cov_everything_blocks_match_the_macos_oracle() {
    let c = case("var-everything");
    let mut r = Report::default();
    r.f64s(
        &c.case_id,
        "value",
        &variances::<P>(&c, false),
        c.output.f64s(),
    );
    r.finish("blocked var(x)");
    assert!(differing(&variances::<Binary64>(&c, false), c.output.f64s()) > 0);
}

#[test]
fn fused_sites_of_parameterized_kernels_match_the_macos_oracle() {
    let mut r = Report::default();

    let c = case("pnorm-log");
    let x = c.inputs.req("x").f64();
    let want = c.output.f64s();
    r.f64s(
        &c.case_id,
        "upper",
        &[pnorm5::<P>(x, 0.0, 1.0, false, true)],
        want,
    );
    r.f64s(
        &c.case_id,
        "lower",
        &[pnorm5::<P>(-x, 0.0, 1.0, true, true)],
        want,
    );
    assert!(differing(&[pnorm5::<Binary64>(x, 0.0, 1.0, false, true)], want) > 0);
    assert!(differing(&[pnorm5::<Binary64>(-x, 0.0, 1.0, true, true)], want) > 0);

    let c = case("qnorm");
    let run_qnorm = |f: fn(f64, f64, f64, bool, bool) -> f64| -> Vec<f64> {
        c.inputs
            .req("p")
            .f64s()
            .iter()
            .map(|&p| f(p, 1.5, 2.0, true, false))
            .collect()
    };
    r.f64s(
        &c.case_id,
        "value",
        &run_qnorm(qnorm5::<P>),
        c.output.f64s(),
    );
    assert!(differing(&run_qnorm(qnorm5::<Binary64>), c.output.f64s()) > 0);

    let c = case("gamma-family");
    let g = c.inputs.req("g").f64s();
    let each = |f: fn(f64) -> f64| g.iter().map(|&x| f(x)).collect::<Vec<_>>();
    r.f64s(
        &c.case_id,
        "gamma",
        &each(gammafn::<P>),
        c.output.req("gamma").f64s(),
    );
    assert!(differing(&each(gammafn::<Binary64>), c.output.req("gamma").f64s()) > 0);
    r.f64s(
        &c.case_id,
        "lgamma",
        &each(lgammafn::<P>),
        c.output.req("lgamma").f64s(),
    );
    assert!(differing(&each(lgammafn::<Binary64>), c.output.req("lgamma").f64s()) > 0);
    r.f64s(
        &c.case_id,
        "digamma",
        &each(digamma::<P>),
        c.output.req("digamma").f64s(),
    );
    assert!(differing(&each(digamma::<Binary64>), c.output.req("digamma").f64s()) > 0);
    let a = c.inputs.req("a").f64s();
    let bb = c.inputs.req("bb").f64s();
    let lb_p: Vec<f64> = a.iter().zip(bb).map(|(&a, &b)| lbeta::<P>(a, b)).collect();
    let lb_b: Vec<f64> = a
        .iter()
        .zip(bb)
        .map(|(&a, &b)| lbeta::<Binary64>(a, b))
        .collect();
    r.f64s(&c.case_id, "lbeta", &lb_p, c.output.req("lbeta").f64s());
    assert!(differing(&lb_b, c.output.req("lbeta").f64s()) > 0);

    let c = case("rnorm");
    let run_rnorm = |f: fn(&mut MersenneTwister, f64, f64) -> f64| -> Vec<f64> {
        let mut rng = MersenneTwister::set_seed(7);
        (0..200).map(|_| f(&mut rng, 3.1, 1.7)).collect()
    };
    r.f64s(&c.case_id, "value", &run_rnorm(rnorm::<P>), c.output.f64s());
    assert!(differing(&run_rnorm(rnorm::<Binary64>), c.output.f64s()) > 0);

    let c = case("lm-fit");
    let x = c.inputs.req("X");
    let (n, p) = (x.dims()[0], x.dims()[1]);
    let fit = lm_fit::<P>(x.f64s(), n, p, c.inputs.req("y").f64s(), 1e-7, false).expect("a fit");
    let fit_b =
        lm_fit::<Binary64>(x.f64s(), n, p, c.inputs.req("y").f64s(), 1e-7, false).expect("a fit");
    let mut lm_diff = 0;
    for (field, got, got_b) in [
        ("qr", &fit.qr, &fit_b.qr),
        ("coefficients", &fit.coefficients, &fit_b.coefficients),
        ("residuals", &fit.residuals, &fit_b.residuals),
        ("effects", &fit.effects, &fit_b.effects),
    ] {
        let want = c.output.req(field).f64s();
        r.f64s(&c.case_id, field, got, want);
        lm_diff += differing(got_b, want);
    }
    assert!(lm_diff > 0);

    let c = case("backsolve");
    let rm = matrix(c.inputs.req("R"));
    let v = c.inputs.req("v").f64s();
    let upper = backsolve::<P>(rm, v, true, false).expect("a solve");
    let transposed = backsolve::<P>(rm, v, true, true).expect("a solve");
    r.f64s(&c.case_id, "upper", &upper, c.output.req("upper").f64s());
    r.f64s(
        &c.case_id,
        "transposed",
        &transposed,
        c.output.req("transposed").f64s(),
    );
    let upper_b = backsolve::<Binary64>(rm, v, true, false).expect("a solve");
    let transposed_b = backsolve::<Binary64>(rm, v, true, true).expect("a solve");
    assert!(differing(&upper_b, c.output.req("upper").f64s()) > 0);
    assert!(differing(&transposed_b, c.output.req("transposed").f64s()) > 0);

    let c = case("sparse");
    let colptr: Vec<usize> = c
        .inputs
        .req("p")
        .i32s()
        .iter()
        .map(|&k| k as usize)
        .collect();
    let s = Csc::new(
        60,
        5,
        colptr,
        c.inputs.req("i").i32s(),
        c.inputs.req("x").f64s().to_vec(),
    )
    .expect("a dgCMatrix");
    let b = c.inputs.req("b").f64s();
    let y = c.inputs.req("y").f64s();
    r.f64s(&c.case_id, "Sb", &s.xb::<P>(b), c.output.req("Sb").f64s());
    r.f64s(
        &c.case_id,
        "Sty",
        &s.xty::<P>(y, 1),
        c.output.req("Sty").f64s(),
    );
    assert!(differing(&s.xb::<Binary64>(b), c.output.req("Sb").f64s()) > 0);
    assert!(differing(&s.xty::<Binary64>(y, 1), c.output.req("Sty").f64s()) > 0);

    r.finish("parameterized fused kernels");
}
