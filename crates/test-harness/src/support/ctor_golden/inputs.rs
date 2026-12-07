//! Decodes golden-case input trees into `susie-core` data structures and options.

use parity::{Node, R_NA_INT, Value};
use susie_core::data::messages::Error;
use susie_core::data::options::OptionSource;
use susie_core::data::params::ModelInit;
use susie_core::data::{
    Dimnames, Matrix, RNum, RScalar, Response, SlotPrior, SlotSchedule, Vector,
};
use susie_core::fit::mismatch::{InitRecord, SerModel};
use susie_core::post::cs::{CredibleSet, CredibleSets};
use susie_core::post::outcome::RArg;
use susie_core::rmath::lapack::Eigen;
use susie_core::rmath::mat::Mat;
use susie_core::rss_lambda::Lambda;

/// The input list, consumed by name so that an input the port ignores fails the run.
pub struct Inputs<'n> {
    items: Vec<(String, &'n Node)>,
}

impl<'n> Inputs<'n> {
    pub fn new(node: &'n Node) -> Inputs<'n> {
        let Value::List(list) = &node.value else {
            panic!("inputs is not a list")
        };
        let names = list.names.as_ref().expect("inputs are named");
        Inputs {
            items: names
                .iter()
                .zip(&list.items)
                .map(|(n, v)| (n.clone().expect("input name"), v))
                .collect(),
        }
    }

    /// The argument `name`, left in place for a later reader.
    pub fn peek(&self, name: &str) -> Option<&'n Node> {
        self.items
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, node)| *node)
    }

    /// No inputs, as for a `control` the call leaves out.
    pub fn empty() -> Inputs<'n> {
        Inputs { items: Vec::new() }
    }

    pub fn take(&mut self, name: &str) -> Option<&'n Node> {
        let at = self.items.iter().position(|(n, _)| n == name)?;
        Some(self.items.remove(at).1)
    }

    pub fn done(self) {
        let left: Vec<&String> = self.items.iter().map(|(n, _)| n).collect();
        assert!(
            left.is_empty(),
            "inputs the decoder does not handle: {left:?}"
        );
    }

    pub fn f64(&mut self, name: &str) -> Option<f64> {
        self.take(name).map(scalar_f64)
    }

    pub fn lgl(&mut self, name: &str) -> Option<bool> {
        self.take(name).map(scalar_lgl)
    }

    pub fn scalar(&mut self, name: &str) -> Option<RScalar> {
        self.take(name).map(r_scalar)
    }

    pub fn nullable_scalar(&mut self, name: &str) -> Option<Option<RScalar>> {
        self.nullable(name, r_scalar)
    }

    pub fn str(&mut self, name: &str) -> Option<String> {
        self.take(name).map(scalar_str)
    }

    /// The value under `name` if the call gives it, with R's `NULL` as `None`.
    fn nullable<T>(&mut self, name: &str, read: impl FnOnce(&Node) -> T) -> Option<Option<T>> {
        self.take(name)
            .map(|n| (!matches!(n.value, Value::Null)).then(|| read(n)))
    }
}

/// A numeric vector whose names the port keeps. An integer vector, such as a
/// `prior_weights = seq_len(p)`, is read as R coerces it.
fn named(node: &Node) -> Vector<'static> {
    match &node.value {
        Value::I32 { data, .. } => {
            check_attrs(node, &[]);
            Vector::new(data.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>())
        }
        _ => vector(node).into_owned(),
    }
}

/// The options a case gives, through the reader the Python layer's dictionaries go through. An
/// option the case leaves out keeps the entry point's default, and a value of the wrong type
/// fails the run.
/// An argument as R's type checks see it.
pub fn node_r_arg(node: &Node) -> RArg {
    match &node.value {
        Value::Null => RArg::Null,
        Value::F64 { data, .. } => RArg::Numeric(data.clone()),
        Value::I32 { data, .. } => RArg::Numeric(
            data.iter()
                .map(|&v| {
                    if v == R_NA_INT {
                        susie_core::rmath::NA_REAL
                    } else {
                        f64::from(v)
                    }
                })
                .collect(),
        ),
        Value::Lgl { data, .. } => logical(data),
        Value::Str { values, .. } => RArg::Character(values.clone()),
        Value::List(list) => RArg::Other(list.items.len()),
    }
}

impl OptionSource for Inputs<'_> {
    type Fail = Error;

    fn r_arg(&mut self, name: &str) -> Result<Option<RArg>, Error> {
        Ok(self.take(name).map(node_r_arg))
    }

    fn number(&mut self, name: &str) -> Result<Option<f64>, Error> {
        Ok(self.f64(name))
    }

    fn nullable_number(&mut self, name: &str) -> Result<Option<Option<f64>>, Error> {
        Ok(self.nullable(name, scalar_f64))
    }

    fn flag(&mut self, name: &str) -> Result<Option<bool>, Error> {
        Ok(self.lgl(name))
    }

    fn string(&mut self, name: &str) -> Result<Option<String>, Error> {
        Ok(self.str(name))
    }

    fn identical(&mut self, name: &str, value: &str) -> Result<Option<bool>, Error> {
        Ok(self.take(name).map(|n| {
            n.attrs.is_none()
                && matches!(&n.value, Value::Str { values, .. }
                    if values.len() == 1 && values[0].as_deref() == Some(value))
        }))
    }

    fn nullable_numbers(&mut self, name: &str) -> Result<Option<Option<Vec<f64>>>, Error> {
        Ok(self.nullable(name, |n| named(n).data.into_owned()))
    }

    fn nullable_named(&mut self, name: &str) -> Result<Option<Option<Vector<'static>>>, Error> {
        Ok(self.nullable(name, named))
    }

    fn lambda(&mut self, name: &str) -> Result<Option<Option<Lambda>>, Error> {
        Ok(self.nullable(name, |node| match &node.value {
            Value::Str { values, .. } => {
                assert_eq!(values[0].as_deref(), Some("estimate"), "lambda");
                Lambda::Estimate
            }
            Value::F64 { data, .. } => Lambda::Value(data[0]),
            other => panic!("lambda is {}", other.kind()),
        }))
    }

    fn model_init(&mut self, name: &str) -> Result<Option<Option<ModelInit>>, Error> {
        Ok(self.nullable(name, model_init))
    }

    fn slot_prior(&mut self, name: &str) -> Result<Option<Option<SlotPrior>>, Error> {
        Ok(self.nullable(name, slot_prior))
    }

    fn skip(&mut self, name: &str) {
        self.take(name);
    }
}

/// Reads a case's options with `read`. The corpus's options are ones R accepted, so an option R
/// rejects fails the run.
pub fn read_options<T>(opts: &mut T, read: impl FnOnce(&mut T) -> Result<(), Error>) {
    read(opts).unwrap_or_else(|e| panic!("an option the reader rejects: {e}"));
}

fn f64_data(node: &Node) -> &[f64] {
    match &node.value {
        Value::F64 { data, .. } => data,
        other => panic!("expected doubles, got {}", other.kind()),
    }
}

pub(super) fn scalar_f64(node: &Node) -> f64 {
    check_attrs(node, &[]);
    let d = f64_data(node);
    assert_eq!(d.len(), 1, "expected one double");
    d[0]
}

/// A double, integer, or non-numeric value, for an option R tests with `is.numeric()`.
fn r_scalar(node: &Node) -> RScalar {
    match &node.value {
        Value::Lgl { data, .. } => RScalar::scalar(&logical(data)),
        Value::I32 { data, .. } => {
            check_attrs(node, &[]);
            let vals: Vec<f64> = data
                .iter()
                .map(|&v| {
                    if v == R_NA_INT {
                        f64::NAN
                    } else {
                        f64::from(v)
                    }
                })
                .collect();
            RScalar::scalar(&RArg::Numeric(vals))
        }
        Value::F64 { data, .. } => {
            check_attrs(node, &[]);
            RScalar::scalar(&RArg::Numeric(data.clone()))
        }
        Value::Str { values, .. } => RScalar::scalar(&RArg::Character(values.clone())),
        _ => RScalar::scalar(&RArg::Other(0)),
    }
}

fn logical(data: &[i32]) -> RArg {
    RArg::Logical(
        data.iter()
            .map(|&v| (v != R_NA_INT).then_some(v == 1))
            .collect(),
    )
}

fn scalar_lgl(node: &Node) -> bool {
    check_attrs(node, &[]);
    match &node.value {
        Value::Lgl { data, .. } if data.len() == 1 && data[0] != R_NA_INT => data[0] == 1,
        _ => panic!("expected one non-NA logical"),
    }
}

fn scalar_str(node: &Node) -> String {
    check_attrs(node, &[]);
    match &node.value {
        Value::Str { values, .. } if values.len() == 1 => values[0].clone().expect("non-NA"),
        _ => panic!("expected one string"),
    }
}

pub fn rnum(node: &Node) -> RNum {
    check_attrs(node, &[]);
    match &node.value {
        Value::I32 { data, .. } if data.len() == 1 => RNum::Int(data[0]),
        Value::F64 { data, .. } if data.len() == 1 => RNum::Dbl(data[0]),
        _ => panic!("expected one number"),
    }
}

fn strs(node: &Node) -> Option<Vec<String>> {
    match &node.value {
        Value::Null => None,
        Value::Str { values, .. } => Some(
            values
                .iter()
                .map(|v| v.clone().expect("non-NA name"))
                .collect(),
        ),
        other => panic!("expected names, got {}", other.kind()),
    }
}

/// Panics on an attribute the decoder would drop: an input may carry only the ones the port
/// takes, such as `names` and `dimnames`, or the `scaled:center` and `scaled:scale` of a
/// `scale()`d `X`, which the individual constructor overwrites.
fn check_attrs(node: &Node, allowed: &[&str]) {
    if let Some(attrs) = &node.attrs {
        for name in attrs.names.iter().flatten().flatten() {
            assert!(
                allowed.contains(&name.as_str()),
                "unhandled attribute {name}"
            );
        }
    }
}

pub fn vector(node: &Node) -> Vector<'_> {
    check_attrs(node, &["names"]);
    let data: std::borrow::Cow<'_, [f64]> = match &node.value {
        Value::F64 { data, .. } => std::borrow::Cow::Borrowed(data),
        Value::I32 { data, .. } => std::borrow::Cow::Owned(
            data.iter()
                .map(|&v| {
                    if v == R_NA_INT {
                        f64::NAN
                    } else {
                        f64::from(v)
                    }
                })
                .collect(),
        ),
        other => panic!("expected doubles, got {}", other.kind()),
    };
    match node.attr("names").and_then(strs) {
        Some(names) => {
            assert_eq!(names.len(), data.len(), "names fit");
            Vector {
                data,
                names: Some(names),
            }
        }
        None => Vector { data, names: None },
    }
}

/// `Xty`: a vector, or a one-column matrix such as `FinemappingConvergence1k$Xty`. R reads the
/// matrix by `length()` and by position, and its row names are not `names()`, so the port takes
/// its values as an unnamed vector.
pub(super) fn xty_vector(node: &Node) -> Vector<'_> {
    match &node.value {
        Value::F64 { shape, data } if shape.len() == 2 && shape[1] == 1 => {
            check_attrs(node, &["dimnames"]);
            Vector::new(&data[..])
        }
        _ => vector(node),
    }
}

/// `X`: R overwrites its `scaled:*` attributes.
pub fn x_matrix(node: &Node) -> Matrix<'_> {
    check_attrs(node, &["dimnames", "scaled:center", "scaled:scale"]);
    matrix_data(node)
}

/// `XtX` and `R`: R keeps any attribute beyond `dimnames`, which the port does not carry.
pub(super) fn matrix(node: &Node) -> Matrix<'_> {
    matrix_with(node, &["dimnames"])
}

/// A matrix that may carry the named attributes, which the caller reads itself.
pub fn matrix_with<'n>(node: &'n Node, allowed: &[&str]) -> Matrix<'n> {
    check_attrs(node, allowed);
    matrix_data(node)
}

/// `attr(R, "eigen")`, when the matrix carries one.
pub fn eigen_attr(node: &Node) -> Option<Eigen> {
    let e = node.attr("eigen")?;
    let Value::F64 { shape, data } = &e.get("vectors").expect("eigen$vectors").value else {
        panic!("eigen$vectors is not doubles")
    };
    Some(Eigen {
        values: f64_data(e.get("values").expect("eigen$values")).to_vec(),
        vectors: Mat::from_vec(shape[0], shape[1], data.clone()).expect("a matrix"),
    })
}

/// `y`: a vector, or a matrix such as `data_small$y`.
pub fn response(node: &Node) -> Response<'_> {
    match &node.value {
        Value::F64 { shape, .. } if shape.len() == 2 => Response::Column(matrix(node)),
        _ => Response::Vector(vector(node)),
    }
}

fn matrix_data(node: &Node) -> Matrix<'_> {
    let Value::F64 { shape, data } = &node.value else {
        panic!("expected a double matrix")
    };
    let [nrow, ncol] = shape[..] else {
        panic!("expected two dimensions, got {shape:?}")
    };
    let dimnames = node.attr("dimnames").map(|dn| {
        let Value::List(list) = &dn.value else {
            panic!("dimnames is not a list")
        };
        assert_eq!(list.items.len(), 2);
        assert!(list.names.is_none(), "named dimnames are not handled");
        Dimnames {
            rows: strs(&list.items[0]),
            cols: strs(&list.items[1]),
        }
    });
    Matrix::new(nrow, ncol, data.as_slice(), dimnames).expect("valid matrix")
}

/// A `susie` object given as `model_init`: the fields a fit reads from it. R keeps the rest of
/// the object but never reads it.
fn model_init(node: &Node) -> ModelInit {
    let mat = |name: &str| {
        let field = node
            .get(name)
            .unwrap_or_else(|| panic!("model_init has no {name}"));
        let m = matrix_data(field);
        Mat::from_vec(m.nrow(), m.ncol(), m.data().to_vec()).expect("a matrix")
    };
    let doubles = |name: &str| node.get(name).map(|field| f64_data(field).to_vec());
    ModelInit {
        alpha: mat("alpha"),
        mu: mat("mu"),
        mu2: mat("mu2"),
        v: doubles("V").map(Into::into),
        sigma2: doubles("sigma2").map(Into::into),
        pi: doubles("pi"),
        ser_model: node
            .at("R_finite_diagnostics/ser_model")
            .map(carried_ser_model),
        mismatch_init: node
            .at("R_finite_diagnostics/R_mismatch_init")
            .map(carried_mismatch_init),
    }
}

/// `model_init$R_finite_diagnostics$R_mismatch_init`, which a warm start carries into its fit.
fn carried_mismatch_init(node: &Node) -> InitRecord {
    let number = |name: &str| f64_data(node.get(name).expect(name))[0];
    let flag = match &node.get("artifact_flag").expect("artifact_flag").value {
        Value::Lgl { data, .. } => (data[0] != i32::MIN).then_some(data[0] == 1),
        other => panic!("artifact_flag is {}", other.kind()),
    };
    InitRecord {
        ld_coherence: number("ld_coherence"),
        lambda_bias: number("lambda_bias"),
        q_art: number("Q_art"),
        artifact_flag: flag,
    }
}

/// `model_init$R_finite_diagnostics$ser_model`, the one-effect model a warm start carries.
fn carried_ser_model(node: &Node) -> SerModel {
    let field = |name: &str| {
        node.get(name)
            .unwrap_or_else(|| panic!("ser_model has no {name}"))
    };
    let row = |name: &str| matrix_data(field(name)).data().to_vec();
    let number = |name: &str| f64_data(field(name))[0];
    let owned = |name: &str| {
        let v = vector(field(name));
        Vector {
            data: std::borrow::Cow::Owned(v.data.to_vec()),
            names: v.names,
        }
    };
    SerModel {
        alpha: row("alpha"),
        mu: row("mu"),
        mu2: row("mu2"),
        lbf: number("lbf"),
        lbf_variable: row("lbf_variable"),
        v: number("V"),
        kl: number("KL"),
        sigma2: number("sigma2"),
        pi: owned("pi"),
        null_index: rnum(field("null_index")),
        z: owned("z"),
        sets: node.get("sets").map(carried_sets),
        variable_names: matrix_data(field("alpha")).colnames().cloned(),
    }
}

/// A `sets` list as `susie_get_cs` returns it, read back into the port's type.
fn carried_sets(node: &Node) -> CredibleSets {
    let requested_coverage = f64_data(node.get("requested_coverage").expect("requested"))[0];
    let Some(Value::List(cs)) = node.get("cs").map(|n| &n.value) else {
        return CredibleSets {
            sets: Vec::new(),
            requested_coverage,
            squared: false,
        };
    };
    let coverage = f64_data(node.get("coverage").expect("coverage"));
    let purity = node.get("purity");
    let squared = purity.is_some_and(|p| p.get("min.sq.corr").is_some());
    let columns: Option<Vec<&[f64]>> = purity.map(|p| {
        let Value::List(cols) = &p.value else {
            panic!("purity is not a data frame")
        };
        cols.items.iter().map(f64_data).collect()
    });
    let names = cs.names.as_ref().expect("the sets are named");
    let sets = cs
        .items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let name = names[i].as_deref().expect("a set name");
            let effect: usize = name
                .strip_prefix('L')
                .expect("L<effect>")
                .parse()
                .expect("an effect");
            let Value::I32 { data, .. } = &item.value else {
                panic!("a set is not integers")
            };
            CredibleSet {
                effect: effect - 1,
                variables: data.iter().map(|&v| v as usize - 1).collect(),
                coverage: coverage[i],
                purity: columns.as_ref().map(|c| [c[0][i], c[1][i], c[2][i]]),
            }
        })
        .collect();
    CredibleSets {
        sets,
        requested_coverage,
        squared,
    }
}

/// One number, which R coerces when the call gave an integer such as `C = 2L`.
fn number(node: &Node) -> f64 {
    rnum(node).value()
}

/// A numeric vector without names, or `None` for R's `NULL`.
pub fn opt_numbers(node: &Node) -> Option<Vec<f64>> {
    check_attrs(node, &[]);
    match &node.value {
        Value::Null => None,
        Value::I32 { data, .. } => Some(data.iter().map(|&v| f64::from(v)).collect()),
        _ => Some(f64_data(node).to_vec()),
    }
}

/// A `slot_prior` argument: the object `slot_prior_betabinom()` or `slot_prior_poisson()`
/// returned in R, rebuilt through the port's constructor from the arguments it records.
fn slot_prior(node: &Node) -> SlotPrior {
    let field = |name: &str| {
        node.get(name)
            .unwrap_or_else(|| panic!("the slot prior has no {name}"))
    };
    let class = node
        .attr("class")
        .and_then(strs)
        .expect("a slot prior has a class");
    let c_hat_init = opt_numbers(field("c_hat_init"));
    let skip = number(field("skip_threshold_multiplier"));
    let built = match class[0].as_str() {
        "slot_prior_betabinom" => {
            let both_default = scalar_lgl(field("ab_was_default"));
            let shape = |name: &str| (!both_default).then(|| number(field(name)));
            SlotPrior::betabinom(shape("a_beta"), shape("b_beta"), c_hat_init, skip)
        }
        "slot_prior_poisson" => {
            let schedule = SlotSchedule::from_r_str(&scalar_str(field("update_schedule")))
                .expect("a schedule the constructor matched");
            let nu = (!scalar_lgl(field("nu_was_default"))).then(|| number(field("nu")));
            SlotPrior::poisson(number(field("C")), nu, schedule, c_hat_init, skip)
        }
        other => panic!("no slot prior of class {other}"),
    };
    built.expect("a prior R constructed")
}
