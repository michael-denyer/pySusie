//! Runs the PR9g calls: the gate's kernels on a sparse matrix, and `susie()` and `susie_auto()`
//! on one. A case passes the matrix as the slots of its compressed sparse column form, which the
//! oracle's `sparse_x()` turns into the class `X_class` names.

use parity::{Node, Value};
use susie_core::data::messages::Error;
use susie_core::data::{Dimnames, SparseMatrix, XMatrix};
use susie_core::fit::sparse_kernels;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::OracleProfile;
use susie_core::rmath::sparse::Csc;

use super::{Run, i32s, matrix_node};
use crate::support::ctor_golden::{Inputs, f64s, list, vector};

fn ints(node: &Node) -> Vec<i64> {
    match &node.value {
        Value::I32 { data, .. } => data.iter().map(|&v| i64::from(v)).collect(),
        Value::F64 { data, .. } => data.iter().map(|&v| v as i64).collect(),
        other => panic!("expected integers, got {}", other.kind()),
    }
}

fn names(node: Option<&Node>) -> Option<Vec<String>> {
    match node.map(|n| &n.value) {
        None | Some(Value::Null) => None,
        Some(Value::Str { values, .. }) => Some(
            values
                .iter()
                .map(|v| v.clone().expect("no NA name"))
                .collect(),
        ),
        Some(other) => panic!("names are {}", other.kind()),
    }
}

/// The matrix a case's slots describe and the class `sparse_x()` makes of it. A `dgRMatrix` and
/// a `dgTMatrix` hold the same matrix, which Matrix converts to the compressed column form for
/// every product and sum; an `lgCMatrix` reads as 1 for `TRUE` and 0 for `FALSE`.
fn slots(inp: &mut Inputs<'_>) -> (SparseMatrix<'static>, String) {
    let rowind: Vec<i32> = ints(inp.take("X_i").expect("X_i"))
        .into_iter()
        .map(|v| v as i32)
        .collect();
    let colptr: Vec<usize> = ints(inp.take("X_p").expect("X_p"))
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let values = vector(inp.take("X_x").expect("X_x")).data.into_owned();
    let dim = ints(inp.take("X_dim").expect("X_dim"));
    let class = inp.str("X_class").unwrap_or_else(|| "dgCMatrix".into());
    let rows = names(inp.take("X_rownames"));
    let cols = names(inp.take("X_colnames"));
    let values = match class.as_str() {
        "dgCMatrix" | "dgRMatrix" | "dgTMatrix" => values,
        "lgCMatrix" => values
            .iter()
            .map(|&v| if v != 0.0 { 1.0 } else { 0.0 })
            .collect(),
        other => panic!("unknown class {other}"),
    };
    let csc = Csc::new(dim[0] as usize, dim[1] as usize, colptr, rowind, values)
        .unwrap_or_else(|e| panic!("the case's slots: {e}"));
    let dimnames = (rows.is_some() || cols.is_some()).then_some(Dimnames { rows, cols });
    let x = SparseMatrix::new(csc, dimnames).expect("dimnames fit the slots");
    (x, class)
}

/// The `X` of a `susie_sparse_case()`. The triplet form is refused: `susie()` fails on it by
/// accident at `if (resid_var < 0)` (`oracle/probes/sparse-gate/entry-points.R`).
pub fn x_input(inp: &mut Inputs<'_>) -> Result<XMatrix<'static>, Error> {
    let (x, class) = slots(inp);
    if class == "dgTMatrix" {
        return Err(Error::Unsupported(
            "susie() on a dgTMatrix X, which susieR fails on by accident",
        ));
    }
    Ok(XMatrix::Sparse(x))
}

/// The oracle's `sparse_kernels_case()`: Matrix's column sums and means, `compute_colSds`,
/// `compute_colstats`, and the three products with the standardized matrix.
pub fn run_kernels<P: OracleProfile>(inputs: &Node) -> Run {
    let mut inp = Inputs::new(inputs);
    let (x, class) = slots(&mut inp);
    let b = vector(inp.take("b").expect("b")).data.into_owned();
    let y = vector(inp.take("y").expect("y")).data.into_owned();
    let m_node = inp.take("M").expect("M");
    let center = inp.lgl("center").unwrap_or(true);
    let scale = inp.lgl("scale").unwrap_or(true);
    inp.done();
    let Value::F64 { shape, data } = &m_node.value else {
        panic!("M is not doubles")
    };
    let m = MatRef::new(shape[0], shape[1], data).expect("L by p");
    if class == "dgTMatrix" {
        // Matrix 1.7-4 returns Inf for colMeans(X, na.rm = TRUE) of a dgTMatrix, which the
        // case records; it is why susie() fails on one.
        let e =
            Error::Unsupported("colMeans(na.rm = TRUE) of a dgTMatrix, which Matrix gets wrong");
        return Run::from_error(&e, Vec::new());
    }
    let mut messages = Vec::new();
    let k = sparse_kernels::<P>(&x.csc, center, scale, &b, &y, m, &mut messages);
    // The column sums of a logical matrix are integers.
    let col_sums = if class == "lgCMatrix" {
        i32s(k.col_sums.iter().map(|&v| v as i32).collect())
    } else {
        f64s(&k.col_sums)
    };
    let output = list(vec![
        ("colSums", col_sums),
        ("colMeans", f64s(&k.col_means)),
        ("colSds", f64s(&k.col_sds)),
        ("cm", f64s(&k.cm)),
        ("csd", f64s(&k.csd)),
        ("d", f64s(&k.d)),
        ("Xb", f64s(&k.xb)),
        ("Xty", f64s(&k.xty)),
        ("MXt", matrix_node(&k.mxt, None)),
    ]);
    Run::from_result(Ok(output), messages)
}
