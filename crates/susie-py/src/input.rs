//! Turns numpy arrays into the column-major buffers `susie-core` reads. A buffer is borrowed
//! whenever its memory already holds the matrix in column-major order, and copied once otherwise.
//! Nothing here adds or multiplies: elements are moved, compared for equal bits, or widened from
//! float32, which is exact.

use std::borrow::Cow;

use numpy::ndarray::ArrayView2;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyString, PyTuple};
use susie_core::data::params::NPurity;
use susie_core::data::{
    Dimnames, Error, Given, Matrix, NonNumericReference, RArg, RScalar, ReferenceMatrix,
    SparseMatrix, Storage, Vector, XMatrix,
};
use susie_core::post::cs::CsCorr;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::matprod::Operand;
use susie_core::rmath::sparse::{Csc, CscError};
use susie_core::stats::univariate::Outcome;

/// How one matrix argument reached the core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handling {
    /// The caller's buffer is read in place, already in column-major order.
    Borrowed,
    /// The caller's row-major buffer of a bitwise-symmetric matrix is read in place as
    /// column-major. That is the transpose, which holds the same bits.
    Transposed,
    /// The elements were copied once into a new column-major buffer.
    Copied,
}

impl Handling {
    pub fn as_str(self) -> &'static str {
        match self {
            Handling::Borrowed => "borrowed",
            Handling::Transposed => "transposed",
            Handling::Copied => "copied",
        }
    }
}

/// Which matrix a credible-set getter's correlation comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorrKind {
    X,
    Xcorr,
}

impl CorrKind {
    /// The core's correlation input from the converted matrix.
    pub fn corr<'m>(self, matrix: &'m Matrix<'_>) -> CsCorr<'m> {
        match self {
            CorrKind::X => CsCorr::X(matrix.view()),
            CorrKind::Xcorr => CsCorr::Xcorr(matrix.view()),
        }
    }

    pub fn corr_matrix<'m>(
        self,
        matrix: &'m Matrix<'_>,
    ) -> susie_core::post::attainable::CorrMatrix<'m> {
        match self {
            CorrKind::X => susie_core::post::attainable::CorrMatrix::X(matrix.view()),
            CorrKind::Xcorr => susie_core::post::attainable::CorrMatrix::Xcorr(matrix.view()),
        }
    }
}

/// The `(name, matrix)` the Python layer passes for a credible-set getter's `X` or `Xcorr`. It
/// stops on a call that gives both before it converts either, so at most one crosses.
pub fn corr_arg<'py>(
    corr: Option<(String, Bound<'py, PyAny>)>,
) -> PyResult<Option<(CorrKind, MatArg<'py>)>> {
    corr.map(|(name, matrix)| {
        let kind = match name.as_str() {
            "X" => CorrKind::X,
            "Xcorr" => CorrKind::Xcorr,
            other => {
                return Err(PyValueError::new_err(format!(
                    "{other} is neither X nor Xcorr"
                )));
            }
        };
        Ok((kind, MatArg::extract(&name, &matrix)?))
    })
    .transpose()
}

/// `(array, row names, column names, storage)` as the Python layer sends a matrix.
type MatTuple<'py> = (
    Bound<'py, PyAny>,
    Option<Vec<String>>,
    Option<Vec<String>>,
    Option<String>,
);

/// A matrix argument with its `dimnames` and the storage mode the caller gave it, held for as
/// long as the core borrows its buffer.
pub struct MatArg<'py> {
    array: MatArray<'py>,
    dimnames: Option<Dimnames>,
    storage: Storage,
}

enum MatArray<'py> {
    F64(PyReadonlyArray2<'py, f64>),
    F32(PyReadonlyArray2<'py, f32>),
    /// A non-numeric or non-2-D input, with only the metadata needed by R's validation checks.
    NonNumeric {
        nrow: usize,
        ncol: usize,
        symmetric: bool,
    },
}

/// The views of a [`MatArg`], which may leave the thread that holds the interpreter lock.
pub struct MatView<'a> {
    view: View<'a>,
    dimnames: Option<Dimnames>,
    storage: Storage,
}

enum View<'a> {
    F64(ArrayView2<'a, f64>),
    F32(ArrayView2<'a, f32>),
    NonNumeric {
        nrow: usize,
        ncol: usize,
        symmetric: bool,
    },
}

impl<'py> MatArg<'py> {
    /// Reads `(array, row names, column names, storage)`, where `array` is a 2-D float64 or
    /// float32 array (or a `(nrow, ncol, symmetric)` tuple for a non-numeric matrix) and `storage`
    /// is the mode R would give the caller's matrix (`"double"` when `None`).
    pub fn extract(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<MatArg<'py>> {
        let (array, rows, cols, storage): MatTuple<'py> = obj.extract()?;
        let storage = storage_of(name, storage.as_deref())?;
        let array = if array.is_instance_of::<PyTuple>() {
            let (nrow, ncol, symmetric): (usize, usize, bool) = array.extract()?;
            MatArray::NonNumeric {
                nrow,
                ncol,
                symmetric,
            }
        } else if let Ok(a) = array.extract::<PyReadonlyArray2<'py, f64>>() {
            check_aligned(name, a.is_aligned())?;
            MatArray::F64(a)
        } else if let Ok(a) = array.extract::<PyReadonlyArray2<'py, f32>>() {
            check_aligned(name, a.is_aligned())?;
            MatArray::F32(a)
        } else {
            return Err(PyTypeError::new_err(format!(
                "{name} must be a 2-D numpy array of float64 or float32"
            )));
        };
        let dimnames = (rows.is_some() || cols.is_some()).then_some(Dimnames { rows, cols });
        Ok(MatArg {
            array,
            dimnames,
            storage,
        })
    }

    /// Reads a 2-D matrix directly from a Python attribute (`SusieFit.alpha`, `model_init.mu`,
    /// etc.). Takes a zero-copy borrow fast path for aligned float64/float32 NumPy arrays and
    /// falls back to `susie_rs._marshal._matrix` for lists, masked arrays, DataFrames, or
    /// unaligned views.
    pub fn extract_direct(
        name: &str,
        obj: &Bound<'py, PyAny>,
        col_names: Option<Vec<String>>,
    ) -> PyResult<MatArg<'py>> {
        let plain_array = obj.is_exact_instance_of::<PyUntypedArray>();
        if plain_array
            && let Ok(a) = obj.extract::<PyReadonlyArray2<'py, f64>>()
            && a.is_aligned()
        {
            let dimnames = col_names.map(|cols| Dimnames {
                rows: None,
                cols: Some(cols),
            });
            return Ok(MatArg {
                array: MatArray::F64(a),
                dimnames,
                storage: Storage::Double,
            });
        }
        if plain_array
            && let Ok(a) = obj.extract::<PyReadonlyArray2<'py, f32>>()
            && a.is_aligned()
        {
            let dimnames = col_names.map(|cols| Dimnames {
                rows: None,
                cols: Some(cols),
            });
            return Ok(MatArg {
                array: MatArray::F32(a),
                dimnames,
                storage: Storage::Double,
            });
        }
        let marshal = obj.py().import("susie_rs._marshal")?;
        let payload = marshal.call_method1("_matrix", (name, obj))?;
        let mut arg = MatArg::extract(name, &payload)?;
        if let Some(cols) = col_names {
            arg.dimnames = Some(Dimnames {
                rows: None,
                cols: Some(cols),
            });
        }
        Ok(arg)
    }

    pub fn view(&self) -> MatView<'_> {
        MatView {
            view: match &self.array {
                MatArray::F64(a) => View::F64(a.as_array()),
                MatArray::F32(a) => View::F32(a.as_array()),
                &MatArray::NonNumeric {
                    nrow,
                    ncol,
                    symmetric,
                } => View::NonNumeric {
                    nrow,
                    ncol,
                    symmetric,
                },
            },
            dimnames: self.dimnames.clone(),
            storage: self.storage,
        }
    }
}

/// The storage mode the Python layer names: `"double"`, `"integer"`, `"logical"` or `"other"`.
pub(crate) fn storage_of(name: &str, storage: Option<&str>) -> PyResult<Storage> {
    Ok(match storage {
        None | Some("double") => Storage::Double,
        Some("integer") => Storage::Integer,
        Some("logical") => Storage::Logical,
        Some("other") => Storage::Other,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "{name} has an unknown storage mode {other}"
            )));
        }
    })
}

impl<'a> MatView<'a> {
    pub fn reference(self, symmetric: bool) -> Result<(ReferenceMatrix<'a>, Handling), Error> {
        if let View::NonNumeric {
            nrow,
            ncol,
            symmetric,
        } = self.view
            && self.storage == Storage::Other
        {
            if self.dimnames.as_ref().is_some_and(|names| {
                names.rows.as_ref().is_some_and(|rows| rows.len() != nrow)
                    || names.cols.as_ref().is_some_and(|cols| cols.len() != ncol)
            }) {
                return Err(Error::Invalid(
                    "dimnames do not match the matrix dimensions".into(),
                ));
            }
            let meta = NonNumericReference {
                nrow,
                ncol,
                symmetric,
            };
            return Ok((ReferenceMatrix::NonNumeric(meta), Handling::Copied));
        }
        self.matrix(symmetric)
            .map(|(matrix, handling)| (matrix.into(), handling))
    }

    /// The matrix in column-major order. `symmetric` says the core treats the argument as a
    /// symmetric matrix (`R`, `XtX`), so a row-major buffer whose mirrored entries hold equal
    /// bits can stand for it unchanged.
    pub fn matrix(self, symmetric: bool) -> Result<(Matrix<'a>, Handling), Error> {
        let ((nrow, ncol), (data, handling)) = match self.view {
            View::F64(a) => (a.dim(), column_major(a, symmetric)),
            View::F32(a) => {
                let data = copy_column_major(a, f64::from);
                (a.dim(), (Cow::Owned(data), Handling::Copied))
            }
            View::NonNumeric {
                nrow: 0, ncol: 0, ..
            } => ((0, 0), (Cow::Borrowed(&[][..]), Handling::Copied)),
            View::NonNumeric { .. } => {
                return Err(Error::Invalid(
                    "matrix argument needs numeric values".into(),
                ));
            }
        };
        let matrix = Matrix::new(nrow, ncol, data, self.dimnames)?.with_storage(self.storage);
        Ok((matrix, handling))
    }
}

pub(crate) fn check_aligned(name: &str, aligned: bool) -> PyResult<()> {
    if aligned {
        Ok(())
    } else {
        // numpy's views do not check alignment, and a misaligned element reference is undefined
        // behaviour. The Python layer copies such arrays before they reach this point.
        Err(PyValueError::new_err(format!(
            "{name} is not aligned to its element size"
        )))
    }
}

fn column_major(a: ArrayView2<'_, f64>, symmetric: bool) -> (Cow<'_, [f64]>, Handling) {
    let (nrow, ncol) = a.dim();
    // The transpose of a Fortran-ordered matrix is in standard (row-major) layout.
    if let Some(data) = a.reversed_axes().to_slice() {
        return (Cow::Borrowed(data), Handling::Borrowed);
    }
    if symmetric
        && nrow == ncol
        && let Some(data) = a.to_slice()
        && is_bitwise_symmetric(data, nrow)
    {
        return (Cow::Borrowed(data), Handling::Transposed);
    }
    (Cow::Owned(copy_column_major(a, |x| x)), Handling::Copied)
}

/// Side of the square tiles that keep both the row and the column reads of a tile in cache.
const TILE: usize = 64;

/// Whether the n by n row-major buffer equals its transpose bit for bit.
fn is_bitwise_symmetric(data: &[f64], n: usize) -> bool {
    for ib in (0..n).step_by(TILE) {
        for jb in (ib..n).step_by(TILE) {
            for i in ib..n.min(ib + TILE) {
                for j in jb.max(i + 1)..n.min(jb + TILE) {
                    if data[i * n + j].to_bits() != data[j * n + i].to_bits() {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Copies any strided matrix into a new column-major buffer, one square tile at a time.
fn copy_column_major<T: Copy>(a: ArrayView2<'_, T>, widen: impl Fn(T) -> f64) -> Vec<f64> {
    let (nrow, ncol) = a.dim();
    let mut out = vec![0.0; nrow * ncol];
    for jb in (0..ncol).step_by(TILE) {
        for ib in (0..nrow).step_by(TILE) {
            for j in jb..ncol.min(jb + TILE) {
                for i in ib..nrow.min(ib + TILE) {
                    out[i + j * nrow] = widen(a[[i, j]]);
                }
            }
        }
    }
    out
}

/// Reads `(array, names)`, where `array` is a contiguous 1-D float64 array, into an owned vector.
/// Vectors have one entry per variable or per sample, so the copy is small beside any matrix.
pub fn vector(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vector<'static>> {
    let (array, names): (Bound<'_, PyAny>, Option<Vec<String>>) = obj.extract()?;
    let Ok(array) = array.extract::<PyReadonlyArray1<'_, f64>>() else {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1-D numpy array of float64"
        )));
    };
    check_aligned(name, array.is_aligned())?;
    let data = array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be contiguous")))?
        .to_vec();
    match names {
        Some(names) => {
            Vector::named(data, names).map_err(|e| PyValueError::new_err(format!("{name}: {e}")))
        }
        None => Ok(Vector::new(data)),
    }
}

/// [`vector`] for an argument that may be `None`.
pub fn optional_vector(
    name: &str,
    obj: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<Vector<'static>>> {
    match obj {
        Some(obj) if !obj.is_none() => vector(name, &obj).map(Some),
        _ => Ok(None),
    }
}

/// `z`, `bhat` or `shat`: `None`, or `((array, names), storage)`, where the vector is as
/// [`vector`] reads it and `storage` the mode R would give the caller's values.
pub fn summary_stat(
    name: &str,
    obj: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<Given<Vector<'static>>>> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(None);
    };
    let (values, storage): (Bound<'_, PyAny>, String) = obj.extract()?;
    Ok(Some(Given {
        value: vector(name, &values)?,
        storage: storage_of(name, Some(&storage))?,
    }))
}

/// A sparse `X` from Python: `(format, nrow, ncol, indptr, indices, data, row names, column
/// names)`, with int64 `indptr`, int32 `indices` and float64 `data`, all contiguous. `format`
/// is `"csc"` or `"csr"`.
pub struct SparseArg<'py> {
    csr: bool,
    nrow: usize,
    ncol: usize,
    indptr: Vec<usize>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f64>,
    dimnames: Option<Dimnames>,
}

/// The views of a [`SparseArg`], which may leave the thread that holds the interpreter lock.
pub struct SparseView<'a> {
    csr: bool,
    nrow: usize,
    ncol: usize,
    indptr: &'a [usize],
    indices: &'a [i32],
    data: &'a [f64],
    dimnames: Option<Dimnames>,
}

/// `X` as `susie` takes it: dense or sparse.
pub enum XArg<'py> {
    Dense(MatArg<'py>),
    Sparse(SparseArg<'py>),
}

pub enum XView<'a> {
    Dense(MatView<'a>),
    Sparse(SparseView<'a>),
}

impl<'py> XArg<'py> {
    /// Reads an explicitly tagged `("dense", mat)` or `("sparse", csc_or_csr)` payload.
    pub fn extract(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<XArg<'py>> {
        let (tag, payload): (String, Bound<'py, PyAny>) = obj.extract()?;
        match tag.as_str() {
            "dense" => MatArg::extract(name, &payload).map(XArg::Dense),
            "sparse" => SparseArg::extract(name, &payload).map(XArg::Sparse),
            other => Err(PyValueError::new_err(format!(
                "{name} must be tagged \"dense\" or \"sparse\", got {other:?}"
            ))),
        }
    }

    pub fn view(&self) -> XView<'_> {
        match self {
            XArg::Dense(m) => XView::Dense(m.view()),
            XArg::Sparse(s) => XView::Sparse(SparseView {
                csr: s.csr,
                nrow: s.nrow,
                ncol: s.ncol,
                indptr: &s.indptr,
                indices: s
                    .indices
                    .as_slice()
                    .expect("contiguous, checked at extraction"),
                data: s
                    .data
                    .as_slice()
                    .expect("contiguous, checked at extraction"),
                dimnames: s.dimnames.clone(),
            }),
        }
    }
}

impl<'py> SparseArg<'py> {
    #[allow(clippy::type_complexity)]
    fn extract(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<SparseArg<'py>> {
        let (format, nrow, ncol, indptr, indices, data, rows, cols): (
            String,
            usize,
            usize,
            PyReadonlyArray1<'py, i64>,
            PyReadonlyArray1<'py, i32>,
            PyReadonlyArray1<'py, f64>,
            Option<Vec<String>>,
            Option<Vec<String>>,
        ) = obj.extract()?;
        let csr = match format.as_str() {
            "csc" => false,
            "csr" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "{name} has sparse format {other:?}; the core takes csc or csr"
                )));
            }
        };
        for (label, aligned, contiguous) in [
            ("indptr", indptr.is_aligned(), true),
            ("indices", indices.is_aligned(), indices.as_slice().is_ok()),
            ("data", data.is_aligned(), data.as_slice().is_ok()),
        ] {
            check_aligned(&format!("{name}.{label}"), aligned)?;
            if !contiguous {
                return Err(PyValueError::new_err(format!(
                    "{name}.{label} must be contiguous"
                )));
            }
        }
        let indptr = indptr
            .as_array()
            .iter()
            .map(|&v| usize::try_from(v))
            .collect::<Result<Vec<usize>, _>>()
            .map_err(|_| {
                PyValueError::new_err(format!("{name}.indptr holds a negative pointer"))
            })?;
        let dimnames = (rows.is_some() || cols.is_some()).then_some(Dimnames { rows, cols });
        Ok(SparseArg {
            csr,
            nrow,
            ncol,
            indptr,
            indices,
            data,
            dimnames,
        })
    }
}

impl<'a> XView<'a> {
    /// The matrix as the core takes it. A CSC matrix with sorted indices is read in place; CSR
    /// is reordered into CSC, and a CSC matrix with unsorted indices is sorted, both on a copy
    /// that moves entries and adds nothing.
    pub fn matrix(self) -> Result<(XMatrix<'a>, Handling), Error> {
        let s = match self {
            XView::Dense(m) => return m.matrix(false).map(|(m, h)| (XMatrix::Dense(m), h)),
            XView::Sparse(s) => s,
        };
        let invalid = |e: CscError| Error::Invalid(format!("X: {e}"));
        let (csc, handling) = if s.csr {
            let csc = csr_to_csc(s.nrow, s.ncol, s.indptr, s.indices, s.data)
                .map_err(|e| Error::Invalid(format!("X: {e}")))?;
            (csc, Handling::Copied)
        } else {
            match Csc::new(s.nrow, s.ncol, s.indptr, s.indices, s.data) {
                Ok(csc) => (csc, Handling::Borrowed),
                Err(CscError::Unsorted { .. }) => {
                    let csc = Csc::sorted(
                        s.nrow,
                        s.ncol,
                        s.indptr.to_vec(),
                        s.indices.to_vec(),
                        s.data.to_vec(),
                    )
                    .map_err(invalid)?;
                    (csc, Handling::Copied)
                }
                Err(e) => return Err(invalid(e)),
            }
        };
        Ok((
            XMatrix::Sparse(SparseMatrix::new(csc, s.dimnames)?),
            handling,
        ))
    }
}

/// The CSC form of an `nrow` by `ncol` CSR matrix: a counting sort of the entries by column, so
/// each column's rows come out in increasing order. Two entries of one position still fail.
fn csr_to_csc(
    nrow: usize,
    ncol: usize,
    indptr: &[usize],
    indices: &[i32],
    data: &[f64],
) -> Result<Csc<'static>, String> {
    // The row pointers have the shape of CSC column pointers of the transpose.
    let rows = Csc::new(ncol, nrow, indptr, indices, data).or_else(|e| match e {
        CscError::Unsorted { .. } => {
            Csc::sorted(ncol, nrow, indptr.to_vec(), indices.to_vec(), data.to_vec())
        }
        other => Err(other),
    });
    // Reported in the CSR's own terms: a "column" of the transpose is a row.
    let rows = rows.map_err(|e| match e {
        CscError::Duplicate { col, row } => {
            format!("row {} holds column index {row} twice", col + 1)
        }
        CscError::RowIndex { col, row } => {
            format!(
                "row {} has column index {row}, outside the columns",
                col + 1
            )
        }
        CscError::Pointers(why) => format!("the row pointers {}", why.replace("columns", "rows")),
        other => other.to_string(),
    })?;
    let nnz = rows.nnz();
    let mut colptr = vec![0usize; ncol + 1];
    for &c in rows.rowind() {
        colptr[c as usize + 1] += 1;
    }
    for j in 0..ncol {
        colptr[j + 1] += colptr[j];
    }
    let mut next = colptr.clone();
    let mut rowind = vec![0i32; nnz];
    let mut values = vec![0.0; nnz];
    for i in 0..nrow {
        let (cs, vs) = rows.col(i);
        for (&c, &v) in cs.iter().zip(vs) {
            let k = next[c as usize];
            rowind[k] = i as i32;
            values[k] = v;
            next[c as usize] += 1;
        }
    }
    Csc::new(nrow, ncol, colptr, rowind, values).map_err(|e| e.to_string())
}

/// Converts a `newx` matrix view into R's `Operand::Vector` or `Operand::Matrix` form.
pub fn newx_operand(m: MatRef<'_>, is_vector: bool) -> Operand<'_> {
    if is_vector {
        Operand::Vector(m.data())
    } else {
        Operand::Matrix(m)
    }
}

/// Parses `n_purity` (`"auto"`, another string as NA, or a numeric scalar).
pub fn n_purity_arg(value: &Bound<'_, PyAny>) -> PyResult<NPurity> {
    if value.is_instance_of::<PyString>() {
        Ok(NPurity::from_r_str(&value.extract::<String>()?))
    } else {
        Ok(NPurity::Value(RScalar::scalar(&rarg(value)?).or_nan()))
    }
}

/// A response `y` / `Y` that may be a vector or a matrix, held across the GIL release.
pub enum OutcomeArg<'py> {
    Vector(Vector<'static>),
    Matrix(MatArg<'py>),
}

/// The sendable view of [`OutcomeArg`].
pub enum OutcomeView<'a> {
    Vector(Vector<'static>),
    Matrix(MatView<'a>),
}

/// The converted matrix or vector backing an [`Outcome`] inside a detached job.
pub enum OutcomeHeld<'a> {
    Vector(Vector<'static>),
    Matrix(Matrix<'a>),
}

impl<'py> OutcomeArg<'py> {
    pub fn extract(name: &str, obj: &Bound<'py, PyAny>, is_matrix: bool) -> PyResult<Self> {
        if is_matrix {
            MatArg::extract(name, obj).map(Self::Matrix)
        } else {
            vector(name, obj).map(Self::Vector)
        }
    }

    pub fn view(&self) -> OutcomeView<'_> {
        match self {
            Self::Vector(v) => OutcomeView::Vector(v.clone()),
            Self::Matrix(m) => OutcomeView::Matrix(m.view()),
        }
    }
}

impl<'a> OutcomeView<'a> {
    pub fn into_held(self) -> Result<OutcomeHeld<'a>, Error> {
        match self {
            Self::Vector(v) => Ok(OutcomeHeld::Vector(v)),
            Self::Matrix(m) => m.matrix(false).map(|(m, _)| OutcomeHeld::Matrix(m)),
        }
    }
}

impl OutcomeHeld<'_> {
    pub fn as_outcome(&self) -> Outcome<'_> {
        match self {
            Self::Vector(v) => Outcome::Vector(&v.data),
            Self::Matrix(m) => Outcome::Matrix(m.view()),
        }
    }

    pub fn matrix_nrow(&self) -> Option<usize> {
        match self {
            Self::Vector(_) => None,
            Self::Matrix(m) => Some(m.nrow()),
        }
    }
}

/// A scalar of a Python argument, as R would hold it.
enum Scalar {
    Na,
    Flag(bool),
    Number(f64),
    Text(String),
    Other,
}

fn scalar(obj: &Bound<'_, PyAny>) -> Scalar {
    if obj.is_none() {
        Scalar::Na
    } else if let Ok(b) = obj.cast::<PyBool>() {
        Scalar::Flag(b.is_true())
    } else if obj.is_instance_of::<PyInt>() || obj.is_instance_of::<PyFloat>() {
        obj.extract().map_or(Scalar::Other, Scalar::Number)
    } else if let Ok(s) = obj.cast::<PyString>() {
        s.to_str()
            .map_or(Scalar::Other, |s| Scalar::Text(s.to_string()))
    } else if let Ok(item) = obj.call_method0("item") {
        // A numpy scalar, such as `np.True_` or `np.float32(0.8)`, as its Python value.
        if item.is(obj) {
            Scalar::Other
        } else {
            scalar(&item)
        }
    } else {
        Scalar::Other
    }
}

/// A Python argument as R's type checks would see it: `None` is NULL, a bool, number or string
/// a vector of one, and a list, tuple or numpy array a vector of its elements, where `None` is
/// NA. numpy values are read through `tolist()`, and an empty string array is R's
/// `character(0)`, which has no elements to show its type.
pub(crate) fn rarg(obj: &Bound<'_, PyAny>) -> PyResult<RArg> {
    if obj.is_none() {
        return Ok(RArg::Null);
    }
    let items: Vec<Bound<'_, PyAny>> =
        if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
            obj.try_iter()?.collect::<PyResult<_>>()?
        } else if obj.hasattr("tolist")? && !obj.is_instance_of::<PyString>() {
            let listed = obj.call_method0("tolist")?;
            // A numeric array is R's double vector even when it is empty or every element is
            // masked, which `tolist()` gives as `None`.
            if is_numeric_array(obj) {
                let items: Vec<Bound<'_, PyAny>> = if listed.is_instance_of::<PyList>() {
                    listed.try_iter()?.collect::<PyResult<_>>()?
                } else {
                    vec![listed]
                };
                if items.iter().all(|v| v.is_none()) {
                    return Ok(RArg::Numeric(vec![susie_core::rmath::NA_REAL; items.len()]));
                }
                return rarg(&PyList::new(obj.py(), items)?.into_any());
            }
            if listed.is_instance_of::<PyList>() {
                if listed.len()? == 0 && is_string_array(obj) {
                    return Ok(RArg::Character(Vec::new()));
                }
                return rarg(&listed);
            }
            vec![listed]
        } else {
            vec![obj.clone()]
        };
    let scalars: Vec<Scalar> = items.iter().map(scalar).collect();
    if scalars.iter().any(|s| matches!(s, Scalar::Other)) {
        return Ok(RArg::Other(items.len()));
    }
    let any = |f: fn(&Scalar) -> bool| scalars.iter().any(f);
    Ok(if any(|s| matches!(s, Scalar::Text(_))) {
        RArg::Character(
            scalars
                .into_iter()
                .map(|s| match s {
                    Scalar::Text(t) => Some(t),
                    Scalar::Na => None,
                    Scalar::Flag(b) => Some(if b { "TRUE" } else { "FALSE" }.to_string()),
                    Scalar::Number(x) => Some(x.to_string()),
                    Scalar::Other => unreachable!("checked above"),
                })
                .collect(),
        )
    } else if any(|s| matches!(s, Scalar::Number(_))) {
        RArg::Numeric(
            scalars
                .into_iter()
                .map(|s| match s {
                    Scalar::Number(x) => x,
                    Scalar::Flag(b) => f64::from(u8::from(b)),
                    _ => susie_core::rmath::NA_REAL,
                })
                .collect(),
        )
    } else {
        RArg::Logical(
            scalars
                .into_iter()
                .map(|s| match s {
                    Scalar::Flag(b) => Some(b),
                    _ => None,
                })
                .collect(),
        )
    })
}

/// The kind of a numpy array's dtype, or `None` for a value without one.
fn dtype_kind(obj: &Bound<'_, PyAny>) -> Option<String> {
    obj.getattr("dtype")
        .and_then(|dtype| dtype.getattr("kind"))
        .and_then(|kind| kind.extract::<String>())
        .ok()
}

/// Whether `obj` is a numpy array of strings.
fn is_string_array(obj: &Bound<'_, PyAny>) -> bool {
    dtype_kind(obj).is_some_and(|kind| kind == "U")
}

/// Whether `obj` is a numpy array of integers or floats.
fn is_numeric_array(obj: &Bound<'_, PyAny>) -> bool {
    dtype_kind(obj).is_some_and(|kind| matches!(kind.as_str(), "i" | "u" | "f"))
}
