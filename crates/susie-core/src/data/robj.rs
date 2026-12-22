//! The R values the constructors pass through: numeric scalars whose storage type the caller
//! chose, named vectors, and matrices with `dimnames`, with the attribute rules of the R
//! operations the constructors apply to them.
//!
//! Derived from: R 4.5.2 src/main/arithmetic.c (a binary operation keeps the attributes of its
//! first operand that has them, and a matrix operand's over a vector's), src/main/bind.c
//! (`cbind` and `rbind` of a matrix and a scalar), src/main/subset.c (`X[i, , drop = FALSE]`)
//! and src/library/base/R/diag.R (`diag()` names its result only when the row and column names
//! are identical). Each rule was checked on the oracle.

use std::borrow::Cow;

use super::messages::{Error, r_double_str, stop};
use crate::rmath::mat::MatRef;

/// An argument as R's type and length checks see it.
#[derive(Clone, Debug, PartialEq)]
pub enum RArg {
    Null,
    /// A double or integer vector. NA is [`crate::rmath::NA_REAL`].
    Numeric(Vec<f64>),
    /// A logical vector, `None` for NA.
    Logical(Vec<Option<bool>>),
    /// A character vector, `None` for NA.
    Character(Vec<Option<String>>),
    /// Anything else, such as a list, with its R length.
    Other(usize),
}

impl RArg {
    pub fn number(x: f64) -> RArg {
        RArg::Numeric(vec![x])
    }

    pub fn string(s: &str) -> RArg {
        RArg::Character(vec![Some(s.to_string())])
    }

    pub fn flag(b: bool) -> RArg {
        RArg::Logical(vec![Some(b)])
    }

    /// The value of a single finite number.
    pub(crate) fn finite_scalar(&self) -> Option<f64> {
        match self {
            RArg::Numeric(v) if v.len() == 1 && v[0].is_finite() => Some(v[0]),
            _ => None,
        }
    }

    /// `!is.logical(x) || length(x) != 1L || is.na(x)` is false: the flag.
    pub(crate) fn scalar_flag(&self) -> Option<bool> {
        match self {
            RArg::Logical(v) if v.len() == 1 => v[0],
            _ => None,
        }
    }
}

/// R's `match.arg(arg, choices)` for one string: the index of the choice `arg` equals, or of the
/// only choice it is a proper prefix of, as `pmatch` finds it. Any other string is R's error.
pub fn match_arg(arg: &str, choices: &[&str]) -> Result<usize, Error> {
    let exact = choices.iter().position(|c| *c == arg);
    let partial = || {
        let mut hits =
            (0..choices.len()).filter(|&i| !arg.is_empty() && choices[i].starts_with(arg));
        match (hits.next(), hits.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        }
    };
    exact.or_else(partial).ok_or_else(|| {
        let quoted: Vec<String> = choices
            .iter()
            .map(|c| format!("\u{201c}{c}\u{201d}"))
            .collect();
        stop(format!("'arg' should be one of {}", quoted.join(", ")))
    })
}

/// `match.arg(arg)` against a function's default choices, with `several.ok = FALSE`.
pub(crate) fn match_choice(arg: &RArg, choices: &[&str]) -> Result<usize, Error> {
    let strings = match arg {
        RArg::Null => return Ok(0),
        RArg::Character(v) => v,
        _ => return Err(stop("'arg' must be NULL or a character vector")),
    };
    let same = strings.len() == choices.len()
        && strings
            .iter()
            .zip(choices)
            .all(|(s, c)| s.as_deref() == Some(*c));
    if same {
        return Ok(0);
    }
    if strings.len() != 1 {
        return Err(stop("'arg' must be of length 1"));
    }
    // pmatch() never matches NA.
    match_arg(strings[0].as_deref().unwrap_or(""), choices)
}

/// An enum whose variants map 1-to-1 to R `match.arg()` string choices.
pub(crate) trait RChoice: Copy + Sized + 'static {
    const ALL: &'static [Self];
    const CHOICES: &'static [&'static str];

    fn from_r_str(arg: &str) -> Result<Self, Error> {
        Ok(Self::ALL[match_arg(arg, Self::CHOICES)?])
    }
}

/// The 0-based index of a 1-based R integer index, `None` for NA and anything below 1.
pub fn from_r_i32(number: i32) -> Option<usize> {
    usize::try_from(number).ok()?.checked_sub(1)
}

/// The 0-based index of a 1-based R double index, truncated toward zero: `None` for NA, an
/// infinity and anything below 1.
pub fn from_r_f64(number: f64) -> Option<usize> {
    if !number.is_finite() {
        return None;
    }
    (number as usize).checked_sub(1)
}

/// An R numeric scalar. `nrow()` gives an integer and `p + 1` a double, and the golden format
/// records which.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RNum {
    Int(i32),
    Dbl(f64),
}

impl RNum {
    pub fn value(self) -> f64 {
        match self {
            RNum::Int(v) => f64::from(v),
            RNum::Dbl(v) => v,
        }
    }

    /// `as.character()`, as `paste()` prints it.
    pub fn r_str(self) -> String {
        match self {
            RNum::Int(v) => v.to_string(),
            RNum::Dbl(v) => r_double_str(v),
        }
    }

    pub(crate) fn from_count(n: usize) -> Result<RNum, Error> {
        i32::try_from(n)
            .map(RNum::Int)
            .map_err(|_| Error::Invalid(format!("dimension {n} exceeds R's integer range")))
    }
}

/// The sample size `n` of `susie_ss()`, `susie_rss()` and `susie_rss_lambda()` as the call gives
/// it. Some of their checks test it with `is.numeric()`, and their arithmetic reads a logical as
/// 0 or 1.
#[derive(Clone, Debug, PartialEq)]
pub enum SampleSize {
    Num(RNum),
    Lgl(bool),
    /// Any other value, such as a string, a logical NA or a vector of another length, as
    /// `paste(n, collapse = "")` prints it. R compares a string with 1 as a string and fails on
    /// the others by accident, so the port refuses one where R would compare it.
    Other(String),
}

impl SampleSize {
    /// `arg` as R holds it. A number in `arg` is a double; an integer comes as [`RNum::Int`]
    /// from the caller instead.
    pub fn of(arg: &RArg) -> SampleSize {
        match arg {
            RArg::Logical(v) if v.len() == 1 && v[0].is_some() => {
                SampleSize::Lgl(v[0] == Some(true))
            }
            RArg::Numeric(v) if v.len() == 1 => SampleSize::Num(RNum::Dbl(v[0])),
            _ => SampleSize::Other(pasted(arg)),
        }
    }

    /// The number, when `is.numeric(n)` is true of one value.
    pub fn number(&self) -> Option<RNum> {
        match self {
            SampleSize::Num(n) => Some(*n),
            _ => None,
        }
    }

    /// The number R's arithmetic and comparisons read, a logical as 0 or 1; `None` for
    /// [`SampleSize::Other`].
    pub fn arithmetic(&self) -> Option<RNum> {
        match self {
            SampleSize::Num(n) => Some(*n),
            SampleSize::Lgl(b) => Some(RNum::Dbl(f64::from(u8::from(*b)))),
            SampleSize::Other(_) => None,
        }
    }

    /// `paste(n, collapse = "")`.
    pub fn pasted(&self) -> String {
        match self {
            SampleSize::Num(n) => n.r_str(),
            SampleSize::Lgl(b) => (if *b { "TRUE" } else { "FALSE" }).to_owned(),
            SampleSize::Other(text) => text.clone(),
        }
    }

    /// Validates an optional sample size for arithmetic (`susie_rss` / `susie_ss`):
    /// refuses non-numeric `Other`, stops with R's NA condition on NaN, and requires `n > 1`.
    pub(crate) fn checked_arithmetic(&self) -> Result<RNum, Error> {
        let n = self
            .arithmetic()
            .ok_or_else(|| super::messages::unsupported(super::messages::N_NOT_NUMBER))?;
        let nv = n.value();
        if nv.is_nan() {
            return Err(super::messages::na_condition());
        }
        if nv <= 1.0 {
            return Err(stop(super::messages::N_NOT_ABOVE_ONE));
        }
        Ok(n)
    }
}

impl From<RNum> for SampleSize {
    fn from(n: RNum) -> SampleSize {
        SampleSize::Num(n)
    }
}

/// An option that R tests with `is.numeric()`, as the call gives it: its doubles, or anything that
/// test refuses, with what `paste0()` makes of it for the messages that print the value.
#[derive(Clone, Debug, PartialEq)]
pub enum RNumeric<T> {
    Dbl(T),
    Other(String),
}

/// A scalar option, which R's `!is.numeric(x) || length(x) != 1` also refuses at any length
/// but one.
pub type RScalar = RNumeric<f64>;

/// A vector option R tests with `is.numeric()`.
pub type RVector = RNumeric<Vec<f64>>;

impl<T> RNumeric<T> {
    /// The doubles, or R's stop with `text` for anything else.
    pub(crate) fn numeric(&self, text: &str) -> Result<&T, Error> {
        match self {
            RNumeric::Dbl(v) => Ok(v),
            RNumeric::Other(_) => Err(stop(text)),
        }
    }
}

impl RScalar {
    /// `arg` as `!is.numeric(x) || length(x) != 1` sees it.
    pub fn scalar(arg: &RArg) -> RScalar {
        match arg {
            RArg::Numeric(v) if v.len() == 1 => RNumeric::Dbl(v[0]),
            _ => RNumeric::Other(pasted(arg)),
        }
    }

    /// The double, or NaN for a value `is.numeric()` refuses. Use it only for a check that stops
    /// on a value that is not finite, or is NA, with the message it gives for one that is not
    /// numeric: there NaN reaches R's stop, and anywhere else it would hide the difference.
    pub fn or_nan(&self) -> f64 {
        match self {
            RNumeric::Dbl(v) => *v,
            RNumeric::Other(_) => f64::NAN,
        }
    }

    /// What `paste0()` makes of the value.
    pub(crate) fn pasted(&self) -> String {
        match self {
            RNumeric::Dbl(v) => r_double_str(*v),
            RNumeric::Other(text) => text.clone(),
        }
    }
}

impl RNumeric<Vec<f64>> {
    /// `arg` as `is.numeric(x)` sees it.
    pub fn vector(arg: &RArg) -> RNumeric<Vec<f64>> {
        match arg {
            RArg::Numeric(v) => RNumeric::Dbl(v.clone()),
            _ => RNumeric::Other(pasted(arg)),
        }
    }
}

/// `paste0(x, collapse = "")`, with NA as `"NA"`. `NULL` pastes as `""`, and so does a list, which
/// R would deparse.
fn pasted(arg: &RArg) -> String {
    let na = "NA";
    match arg {
        RArg::Null | RArg::Other(_) => String::new(),
        RArg::Numeric(v) => v.iter().map(|&x| r_double_str(x)).collect(),
        RArg::Logical(v) => v
            .iter()
            .map(|b| match b {
                Some(true) => "TRUE",
                Some(false) => "FALSE",
                None => na,
            })
            .collect(),
        RArg::Character(v) => v.iter().map(|s| s.as_deref().unwrap_or(na)).collect(),
    }
}

/// R's `dimnames` attribute. A matrix without the attribute has `None` for its `Dimnames`;
/// `Dimnames { rows: None, cols: None }` is `list(NULL, NULL)`, which subsetting keeps and
/// `cbind` drops.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dimnames {
    pub rows: Option<Vec<String>>,
    pub cols: Option<Vec<String>>,
}

impl Dimnames {
    /// `t(x)`.
    pub fn transposed(&self) -> Dimnames {
        Dimnames {
            rows: self.cols.clone(),
            cols: self.rows.clone(),
        }
    }

    /// `diag(x)` names its result with the row names when they equal the column names.
    pub fn diag_names(&self) -> Option<Vec<String>> {
        match (&self.rows, &self.cols) {
            (Some(r), Some(c)) if r == c => Some(r.clone()),
            _ => None,
        }
    }
}

fn padded(names: &Option<Vec<String>>) -> Option<Vec<String>> {
    names.as_ref().map(|v| {
        let mut v = v.clone();
        v.push(String::new());
        v
    })
}

/// The dimnames of `cbind(x, 0)`: an empty name for the new column, and no attribute when both
/// parts are `NULL`.
pub(crate) fn cbind_zero_dimnames(dn: Option<&Dimnames>) -> Option<Dimnames> {
    let dn = dn?;
    let out = Dimnames {
        rows: dn.rows.clone(),
        cols: padded(&dn.cols),
    };
    (out.rows.is_some() || out.cols.is_some()).then_some(out)
}

/// The dimnames of `cbind(rbind(x, 0), 0)`.
pub(crate) fn pad_both_dimnames(dn: Option<&Dimnames>) -> Option<Dimnames> {
    let dn = dn?;
    let out = Dimnames {
        rows: padded(&dn.rows),
        cols: padded(&dn.cols),
    };
    (out.rows.is_some() || out.cols.is_some()).then_some(out)
}

/// A double vector with an optional `names` attribute.
#[derive(Clone, Debug, PartialEq)]
pub struct Vector<'a> {
    pub data: Cow<'a, [f64]>,
    pub names: Option<Vec<String>>,
}

impl<'a> Vector<'a> {
    pub fn new(data: impl Into<Cow<'a, [f64]>>) -> Vector<'a> {
        Vector {
            data: data.into(),
            names: None,
        }
    }

    pub fn named(data: impl Into<Cow<'a, [f64]>>, names: Vec<String>) -> Result<Vector<'a>, Error> {
        let data = data.into();
        if names.len() != data.len() {
            return Err(Error::Invalid(format!(
                "{} names for a vector of length {}",
                names.len(),
                data.len()
            )));
        }
        Ok(Vector {
            data,
            names: Some(names),
        })
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn into_owned(self) -> Vector<'static> {
        Vector {
            data: Cow::Owned(self.data.into_owned()),
            names: self.names,
        }
    }

    /// `c(x, 0)`: an empty name for the new element when `x` is named.
    pub(crate) fn push_zero(self) -> Vector<'static> {
        self.push(0.0)
    }

    /// `c(x, value)` for an unnamed `value`: an empty name for it when `x` is named.
    pub(crate) fn push(self, value: f64) -> Vector<'static> {
        let mut data = self.data.into_owned();
        data.push(value);
        Vector {
            data: Cow::Owned(data),
            names: padded(&self.names),
        }
    }

    /// `rep(x, len)` for a vector of length 1: the name is repeated with the value.
    pub(crate) fn repeated(&self, len: usize) -> Vector<'static> {
        Vector {
            data: Cow::Owned(vec![self.data[0]; len]),
            names: self.names.as_ref().map(|n| vec![n[0].clone(); len]),
        }
    }

    /// `f(x)` element by element, for an `f` that keeps the names, as R arithmetic with an
    /// unnamed scalar does.
    pub(crate) fn map(self, f: impl Fn(f64) -> f64) -> Vector<'static> {
        Vector {
            data: Cow::Owned(self.data.iter().map(|&v| f(v)).collect()),
            names: self.names,
        }
    }

    /// `x[idx]` for 0-based `idx`.
    pub(crate) fn subset(&self, idx: &[usize]) -> Vector<'static> {
        Vector {
            data: Cow::Owned(idx.iter().map(|&i| self.data[i]).collect()),
            names: self
                .names
                .as_ref()
                .map(|nm| idx.iter().map(|&i| nm[i].clone()).collect()),
        }
    }
}

/// The `y` of `susie()`: a double vector, or a one-column matrix such as `data_small$y`. R keeps
/// the matrix's `dim` and `dimnames` through `y - mean_y`, and `y[i]` drops every attribute.
#[derive(Clone, Debug, PartialEq)]
pub enum Response<'a> {
    Vector(Vector<'a>),
    Column(Matrix<'a>),
}

impl<'a> From<Vector<'a>> for Response<'a> {
    fn from(v: Vector<'a>) -> Response<'a> {
        Response::Vector(v)
    }
}

impl<'a> Response<'a> {
    pub fn into_owned(self) -> Response<'static> {
        match self {
            Self::Vector(v) => Response::Vector(v.into_owned()),
            Self::Column(m) => Response::Column(m.into_owned()),
        }
    }

    pub fn values(&self) -> &[f64] {
        match self {
            Response::Vector(v) => &v.data,
            Response::Column(m) => m.data(),
        }
    }

    /// `y[idx]` for 0-based `idx`.
    pub(crate) fn subset(&self, idx: &[usize]) -> Response<'static> {
        match self {
            Response::Vector(v) => Response::Vector(v.subset(idx)),
            Response::Column(m) => {
                let data = m.data();
                Response::Vector(Vector::new(
                    idx.iter().map(|&i| data[i]).collect::<Vec<_>>(),
                ))
            }
        }
    }

    /// `f(y)` element by element, keeping the attributes.
    pub(crate) fn map(self, f: impl Fn(f64) -> f64) -> Response<'static> {
        match self {
            Response::Vector(v) => Response::Vector(v.map(f)),
            Response::Column(m) => {
                let (nrow, ncol, data, dimnames) = m.into_parts();
                let data = Cow::Owned(data.iter().map(|&v| f(v)).collect());
                Response::Column(Matrix::from_parts(nrow, ncol, data, dimnames))
            }
        }
    }
}

/// The storage mode R gives a value the caller passed. The port holds every value as doubles,
/// and R's type checks read the mode: `is.numeric()` takes integers and doubles, and
/// `is.double()` doubles alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Storage {
    #[default]
    Double,
    Integer,
    Logical,
    /// Any other value, such as strings or a sparse matrix where R wants a dense one, held as a
    /// placeholder of NaN.
    Other,
}

impl Storage {
    /// `is.numeric()`.
    pub fn is_numeric(self) -> bool {
        matches!(self, Storage::Double | Storage::Integer)
    }
}

/// A value the caller gave, as doubles, with the storage mode R's checks read.
#[derive(Clone, Debug, PartialEq)]
pub struct Given<T> {
    pub value: T,
    pub storage: Storage,
}

impl<T> From<T> for Given<T> {
    fn from(value: T) -> Given<T> {
        Given {
            value,
            storage: Storage::Double,
        }
    }
}

/// A column-major double matrix with an optional `dimnames` attribute. The data may be borrowed
/// from the caller, so a constructor that leaves it unchanged copies nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix<'a> {
    nrow: usize,
    ncol: usize,
    data: Cow<'a, [f64]>,
    pub dimnames: Option<Dimnames>,
    /// The caller's storage mode, which the constructors' type checks read. A matrix the port
    /// builds is double.
    storage: Storage,
}

impl<'a> Matrix<'a> {
    pub fn into_owned(self) -> Matrix<'static> {
        Matrix {
            data: Cow::Owned(self.data.into_owned()),
            ..self
        }
    }

    pub fn new(
        nrow: usize,
        ncol: usize,
        data: impl Into<Cow<'a, [f64]>>,
        dimnames: Option<Dimnames>,
    ) -> Result<Matrix<'a>, Error> {
        let data = data.into();
        if nrow.checked_mul(ncol) != Some(data.len()) {
            return Err(Error::Invalid(format!(
                "{} values for a {nrow} by {ncol} matrix",
                data.len()
            )));
        }
        if let Some(dn) = &dimnames {
            let bad_rows = dn.rows.as_ref().is_some_and(|r| r.len() != nrow);
            let bad_cols = dn.cols.as_ref().is_some_and(|c| c.len() != ncol);
            if bad_rows || bad_cols {
                return Err(Error::Invalid(
                    "dimnames do not match the matrix dimensions".into(),
                ));
            }
        }
        Ok(Matrix {
            nrow,
            ncol,
            data,
            dimnames,
            storage: Storage::Double,
        })
    }

    /// The matrix with the storage mode the caller gave it.
    pub fn with_storage(self, storage: Storage) -> Matrix<'a> {
        Matrix { storage, ..self }
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }

    pub fn nrow(&self) -> usize {
        self.nrow
    }

    pub fn ncol(&self) -> usize {
        self.ncol
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// True when the data is still the caller's, uncopied.
    pub fn is_borrowed(&self) -> bool {
        matches!(self.data, Cow::Borrowed(_))
    }

    pub fn view(&self) -> MatRef<'_> {
        MatRef::new(self.nrow, self.ncol, &self.data).expect("shape checked at construction")
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i + j * self.nrow]
    }

    pub(crate) fn into_parts(self) -> (usize, usize, Cow<'a, [f64]>, Option<Dimnames>) {
        (self.nrow, self.ncol, self.data, self.dimnames)
    }

    pub(crate) fn from_parts(
        nrow: usize,
        ncol: usize,
        data: Cow<'a, [f64]>,
        dimnames: Option<Dimnames>,
    ) -> Matrix<'a> {
        debug_assert_eq!(nrow * ncol, data.len());
        Matrix {
            nrow,
            ncol,
            data,
            dimnames,
            storage: Storage::Double,
        }
    }

    /// The column names, when the matrix has them.
    pub fn colnames(&self) -> Option<&Vec<String>> {
        self.dimnames.as_ref()?.cols.as_ref()
    }

    /// `X[rows, , drop = FALSE]` for 0-based `rows`, with room for `spare_cols` more columns so
    /// a later [`Matrix::cbind_zero`] does not reallocate. Like R's subsetting, it keeps the
    /// storage mode.
    pub(crate) fn subset_rows(&self, rows: &[usize], spare_cols: usize) -> Matrix<'static> {
        let mut data = Vec::with_capacity(rows.len() * (self.ncol + spare_cols));
        for j in 0..self.ncol {
            let col = &self.data[j * self.nrow..(j + 1) * self.nrow];
            data.extend(rows.iter().map(|&i| col[i]));
        }
        let dimnames = self.dimnames.as_ref().map(|dn| Dimnames {
            rows: dn
                .rows
                .as_ref()
                .map(|r| rows.iter().map(|&i| r[i].clone()).collect()),
            cols: dn.cols.clone(),
        });
        Matrix::from_parts(rows.len(), self.ncol, Cow::Owned(data), dimnames)
            .with_storage(self.storage)
    }

    /// `X[, cols, drop = FALSE]` for 0-based `cols`, in the storage mode of `X`.
    pub(crate) fn subset_cols(&self, cols: &[usize]) -> Matrix<'static> {
        let all_rows: Vec<usize> = (0..self.nrow).collect();
        self.subset(&all_rows, cols, 0)
    }

    /// `M[idx, idx]` for 0-based `idx` of length two or more, in a buffer of at least `capacity`
    /// values.
    pub(crate) fn subset_square(&self, idx: &[usize], capacity: usize) -> Matrix<'static> {
        self.subset(idx, idx, capacity)
    }

    fn subset(&self, rows: &[usize], cols: &[usize], capacity: usize) -> Matrix<'static> {
        let mut data = Vec::with_capacity(capacity.max(rows.len() * cols.len()));
        for &j in cols {
            let col = &self.data[j * self.nrow..(j + 1) * self.nrow];
            data.extend(rows.iter().map(|&i| col[i]));
        }
        let pick = |names: &Option<Vec<String>>, idx: &[usize]| {
            names
                .as_ref()
                .map(|n| idx.iter().map(|&i| n[i].clone()).collect())
        };
        let dimnames = self.dimnames.as_ref().map(|dn| Dimnames {
            rows: pick(&dn.rows, rows),
            cols: pick(&dn.cols, cols),
        });
        Matrix::from_parts(rows.len(), cols.len(), Cow::Owned(data), dimnames)
            .with_storage(self.storage)
    }

    /// `cbind(X, 0)`, as one allocation of the padded size: a borrowed `X` is copied into it, an
    /// owned one grows into its spare capacity.
    pub(crate) fn cbind_zero(self) -> Matrix<'static> {
        let target = self.nrow * (self.ncol + 1);
        let mut data = match self.data {
            Cow::Owned(mut v) => {
                v.reserve_exact(target - v.len());
                v
            }
            Cow::Borrowed(b) => {
                let mut v = Vec::with_capacity(target);
                v.extend_from_slice(b);
                v
            }
        };
        data.resize(target, 0.0);
        let dimnames = cbind_zero_dimnames(self.dimnames.as_ref());
        Matrix::from_parts(self.nrow, self.ncol + 1, Cow::Owned(data), dimnames)
    }
}

#[cfg(test)]
mod tests {
    use super::{from_r_f64, from_r_i32};

    #[test]
    fn r_indices_must_reach_the_first_column() {
        for missing in [0.0, -0.0, 0.5, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(from_r_f64(missing), None);
        }
        for missing in [0, -1, i32::MIN] {
            assert_eq!(from_r_i32(missing), None);
        }
        assert_eq!(from_r_f64(1.0), Some(0));
        assert_eq!(from_r_i32(2), Some(1));
    }
}
