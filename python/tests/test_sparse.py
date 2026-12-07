"""Sparse ``X`` in ``susie``: the committed oracle fixtures, every form the package reads, and
the entry points that refuse a sparse matrix. The SciPy tests skip where SciPy is missing; the
rest use a matrix of the package's own duck-typed form."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from conftest import FIT_ARRAYS, FIXTURES, flipped, needs_fits, needs_linux_fixtures, same_bits

import susie_parity as parity
import susie_rs
from susie_parity import sparse as _parity_sparse
from susie_parity.sparse import DuckSparse
from susie_rs import _fit as fit_module

M3 = FIXTURES / "m3"
CASES = sorted(
    f"{slice_}/{path.name}"
    for slice_ in ("sparse", "sparse-options")
    for path in (M3 / slice_).iterdir()
    if path.is_dir()
)


@needs_fits
@pytest.mark.parametrize("fmt", ["csc", "csr"])
@pytest.mark.parametrize("payload", [1, 30])
def test_sparse_masked_data_stops_regardless_of_hidden_value(fmt, payload):
    x = _csc(np.array([[1, 0], [1, 3], [0, 1], [2, 0], [0, 2]]))
    if fmt == "csr":
        x = _parity_sparse._csr(*x.shape, x.indptr, x.indices, x.data)
    x.data = np.ma.array(x.data, mask=np.arange(x.data.size) == 0)
    x.data.data[0] = payload
    with pytest.raises(ValueError, match="X contains NA") as error:
        susie_rs.susie(x, [0, 2, 1, 3, -1], L=1, seed=3)
    assert error.value.r_stop


@pytest.mark.parametrize("slot", ["indices", "indptr"])
def test_missing_sparse_positions_are_rejected(slot):
    x = _csc(np.eye(3))
    values = getattr(x, slot)
    setattr(x, slot, np.ma.array(values, mask=np.arange(values.size) == 0))
    with pytest.raises(ValueError, match=f"X.{slot} contains a missing index"):
        susie_rs.susie(x, [0.0, 1.0, 2.0], L=1, seed=3)


@needs_fits
@pytest.mark.parametrize("fmt", ["csc", "csr"])
def test_sparse_sufficient_statistics(fmt):
    x = _csc(np.array([[1.0, 0, 0], [0, -2, 0], [3, 1, 3], [0, 1, 5]]))
    if fmt == "csr":
        x = _parity_sparse._csr(*x.shape, x.indptr, x.indices, x.data)
    y = np.array([1.0, 4, -5, 3])
    stats = susie_rs.compute_suff_stat(x, y)
    # susieR 2.0.0 with Matrix 1.7-4, for the same compressed design.
    assert same_bits(stats.XtX, np.array([[6.0, 3, 1], [3, 6, 8], [1, 8, 18]]))
    assert same_bits(stats.Xty, np.array([-17.0, -10, -6]))
    assert same_bits(stats.X_colmeans, np.array([1.0, 0, 2]))
    assert (stats.n, stats.y_mean, stats.yty) == (4, 0.75, 48.75)
    assert stats.XtX.flags.f_contiguous and not stats.XtX.flags.writeable
    with pytest.raises(ValueError, match="non-conformable arguments") as error:
        susie_rs.compute_suff_stat(x, y.reshape(-1, 1))
    assert error.value.r_stop


def test_symmetric_sparse_values_follow_matrix_rules():
    x = DuckSparse(np.array([0, 1, 2]), np.array([1, 0]), np.array([np.nan, np.nan]), (2, 2), "csc")
    assert susie_rs.is_symmetric_matrix(x)
    x.data[0] = 0.0
    assert not susie_rs.is_symmetric_matrix(x)
    assert susie_rs.is_symmetric_matrix(_csc(np.eye(2)))
    assert not susie_rs.is_symmetric_matrix(_csc(np.zeros((2, 3))))


@needs_linux_fixtures
@needs_fits
@pytest.mark.parametrize("case", CASES)
def test_sparse_fixtures_match_the_oracle(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", susie_rs.SusieWarning)
        report = parity.run_case(M3 / case)
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"), [("sparse/a-default", "alpha"), ("sparse/b-lgC", "pip")]
)
@needs_linux_fixtures
def test_sparse_fails_on_one_flipped_bit(case, field):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", susie_rs.SusieWarning)
        report = flipped(M3 / case, field)
    assert not report["passed"]
    assert sum(f["mismatches"] for f in report["fields"]) == 1
    assert [f["path"] for f in report["fields"]] == [f"output/{field}"], report


def _design(seed=3, n=150, p=40, prob=0.06):
    rng = np.random.default_rng(seed)
    dense = (rng.random((n, p)) < prob) * rng.integers(1, 3, (n, p)).astype(np.float64)
    y = dense[:, 4] - 0.8 * dense[:, 21] + rng.standard_normal(n)
    return np.asfortranarray(dense), y


def _csc(dense):
    """``dense`` as a duck-typed CSC matrix, rows increasing in each column."""
    n, p = dense.shape
    indptr, indices, data = [0], [], []
    for j in range(p):
        rows = np.flatnonzero(dense[:, j])
        indices.extend(rows)
        data.extend(dense[rows, j])
        indptr.append(len(indices))
    return DuckSparse(
        np.array(indptr, dtype=np.int64),
        np.array(indices, dtype=np.int32),
        np.array(data, dtype=np.float64),
        (n, p),
        "csc",
    )


def _fit(X, y, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", susie_rs.SusieWarning)
        return susie_rs.susie(X, y, L=5, seed=1, **kw)


def _same_fit(a, b):
    for name in FIT_ARRAYS:
        assert same_bits(getattr(a, name), getattr(b, name)), name


@needs_fits
def test_sparse_csc_is_read_in_place_and_other_forms_give_its_bits():
    dense, y = _design()
    csc = _csc(dense)
    base = _fit(csc, y)
    assert fit_module.last_handled() == {"X": "borrowed"}
    # The same matrix with int64 indices: they are narrowed on a copy, the values read in place.
    wide = DuckSparse(csc.indptr, csc.indices.astype(np.int64), csc.data, csc.shape, "csc")
    _same_fit(base, _fit(wide, y))
    assert fit_module.last_handled() == {"X": "borrowed"}
    # Unsorted rows in a column are sorted on a copy, which adds nothing.
    shuffled = DuckSparse(csc.indptr, csc.indices.copy(), csc.data.copy(), csc.shape, "csc")
    a, b = csc.indptr[2], csc.indptr[3]
    shuffled.indices[a:b] = shuffled.indices[a:b][::-1]
    shuffled.data[a:b] = shuffled.data[a:b][::-1]
    _same_fit(base, _fit(shuffled, y))


@needs_fits
def test_sparse_csr_gives_the_csc_fit():
    dense, y = _design(4)
    csc = _csc(dense)
    csr = _csc(np.asfortranarray(dense.T))
    csr = DuckSparse(csr.indptr, csr.indices, csr.data, dense.shape, "csr")
    _same_fit(_fit(csc, y), _fit(csr, y))
    assert fit_module.last_handled() == {"X": "copied"}


@needs_fits
def test_sparse_slots_that_no_dgcmatrix_holds_are_rejected():
    dense, y = _design(5)
    csc = _csc(dense)
    a = int(csc.indptr[1])
    dup = csc.indices.copy()
    if csc.indptr[1] - csc.indptr[0] >= 2:
        dup[a - 1] = dup[a - 2]
        with pytest.raises(ValueError, match="twice"):
            _fit(DuckSparse(csc.indptr, dup, csc.data, csc.shape, "csc"), y)
    bad = csc.indices.copy()
    bad[0] = dense.shape[0]
    with pytest.raises(ValueError, match="outside the rows"):
        _fit(DuckSparse(csc.indptr, bad, csc.data, csc.shape, "csc"), y)
    with pytest.raises(NotImplementedError, match="dgTMatrix"):
        _fit(DuckSparse(csc.indptr, csc.indices, csc.data, csc.shape, "coo"), y)
    with pytest.raises(TypeError, match="tocsc"):
        _fit(DuckSparse(csc.indptr, csc.indices, csc.data, csc.shape, "lil"), y)
    # A CSR matrix's errors name its rows and columns.
    csr = _csc(np.asfortranarray(dense.T))
    bad = csr.indices.copy()
    bad[0] = dense.shape[1]
    with pytest.raises(ValueError, match=r"row \d+ has column index \d+, outside the columns"):
        _fit(DuckSparse(csr.indptr, bad, csr.data, dense.shape, "csr"), y)


@needs_fits
def test_sparse_refusals_follow_susier():
    dense, y = _design(6)
    csc = _csc(dense)
    # susieR stops with its own message on a sparse X in susie_rss.
    z = np.ones(dense.shape[1])
    with pytest.raises(ValueError, match="X must be a numeric matrix."):
        susie_rs.susie_rss(z, X=csc, n=dense.shape[0])
    # It fails by accident on a sparse XtX or R, and densifies for unmappable effects.
    with pytest.raises(NotImplementedError, match="sparse XtX"):
        susie_rs.susie_ss(csc, z, 1.0, 10)
    with pytest.raises(NotImplementedError, match="sparse R"):
        susie_rs.susie_rss(z, csc, n=10)
    with pytest.raises(NotImplementedError, match="unmappable_effects"):
        _fit(csc, y, unmappable_effects="inf")
    # A constant column whose one-pass sd rounds below zero.
    const = np.column_stack([np.full(200, 0.1), (np.arange(200) % 5 == 0).astype(float)])
    with pytest.raises(NotImplementedError, match="one-pass sd"):
        _fit(_csc(np.asfortranarray(const)), np.arange(200) % 7 * 1.0)
    # susieR's own stops come first (sparse/nan-sd-null-weight, sparse/a-inf-prior-weights).
    with pytest.raises(ValueError, match="Null weight must be between 0 and 1"):
        _fit(_csc(np.asfortranarray(const)), np.arange(200) % 7 * 1.0, null_weight=1.5)
    with pytest.raises(ValueError, match="Prior weights must have length p"):
        _fit(csc, y, unmappable_effects="inf", prior_weights=np.ones(3))
    with pytest.raises(NotImplementedError, match="one row"):
        _fit(_csc(np.asfortranarray(dense[:1])), y[:1])


class _TwoDimensional(DuckSparse):
    """A duck-typed sparse matrix that reports two dimensions, as SciPy's do."""

    ndim = 2


@pytest.mark.parametrize("name", ["R", "X"])
def test_susie_rss_stops_on_a_sparse_panel(name):
    # is.matrix() is FALSE for a dgCMatrix, so susieR's check of each panel stops on it.
    dense, _ = _design(6)
    p = dense.shape[1]
    first = np.eye(p) if name == "R" else dense
    csc = _csc(first)
    panel = _TwoDimensional(csc.indptr, csc.indices, csc.data, csc.shape, csc.format)
    panels = {name: [first, panel]}
    with pytest.raises(ValueError, match=f"Each element of {name} list must be a numeric matrix."):
        susie_rs.susie_rss(np.ones(p), panels.pop("R", None), n=dense.shape[0], **panels)


@needs_fits
def test_the_getters_read_the_fit():
    dense, y = _design(7)
    fit = _fit(_csc(dense), y)
    assert susie_rs.susie_get_objective(fit) == fit.elbo[-1]
    assert same_bits(susie_rs.susie_get_objective(fit, last_only=False), fit.elbo)
    assert susie_rs.susie_get_niter(fit) == fit.niter
    assert same_bits(susie_rs.susie_get_prior_variance(fit), fit.V)
    assert susie_rs.susie_get_residual_variance(fit) == fit.sigma2
    lfsr = susie_rs.susie_get_lfsr(fit)
    assert lfsr.shape == (fit.alpha.shape[0],)
    s = susie_rs.summary(fit)
    assert s.vars["variable_prob"].shape == (dense.shape[1],)
    assert s.cs is None or len(s.cs["cs"]) == len(fit.sets.cs)


@needs_fits
@needs_linux_fixtures
def test_the_vignette_fit_from_a_scipy_matrix_matches_the_oracle(monkeypatch):
    """The `sparse_susie_eval.Rmd` fit, with X a SciPy CSC matrix in place of the duck type."""
    sparse = pytest.importorskip("scipy.sparse")
    duck = _parity_sparse.sparse_x

    def as_scipy(arguments):
        m = duck(arguments)
        assert isinstance(m, DuckSparse)
        return sparse.csc_matrix((m.data, m.indices, m.indptr), shape=m.shape)

    monkeypatch.setattr(_parity_sparse, "sparse_x", as_scipy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", susie_rs.SusieWarning)
        report = parity.run_case(M3 / "sparse/vignette-default")
    assert report["passed"], report
    assert fit_module.last_handled() == {"X": "borrowed"}


@needs_fits
def test_scipy_matrices_and_arrays_give_the_duck_typed_fit():
    sparse = pytest.importorskip("scipy.sparse")
    dense, y = _design(8)
    base = _fit(_csc(dense), y)
    for make in ("csc_matrix", "csr_matrix", "csc_array", "csr_array"):
        if not hasattr(sparse, make):
            continue
        _same_fit(base, _fit(getattr(sparse, make)(dense), y))
    with pytest.raises(NotImplementedError, match="tocsc"):
        _fit(sparse.coo_matrix(dense), y)
    with pytest.raises(TypeError, match="tocsc"):
        _fit(sparse.lil_matrix(dense), y)
    # An explicit zero stays a stored entry, as in a dgCMatrix, and the fit runs.
    m = sparse.csc_matrix(dense)
    m.data[0] = 0.0
    assert m.nnz == np.count_nonzero(dense)
    _fit(m, y)
