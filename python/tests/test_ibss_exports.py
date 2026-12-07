"""Public coordinate ascent supplied with caller-owned blocks."""

import numpy as np
import pytest

import susie_rs as sr


def test_block_ascent_forwards_data_and_handles_explicit_convergence():
    seen = []

    def step(model, data, iteration):
        seen.append((data, iteration))
        return {
            "model": {"elbo": model["elbo"] + data},
            "data": data + 1,
            "converged": np.bool_(iteration == 2),
        }

    result = sr.block_coordinate_ascent({"elbo": np.array([5.0])}, 2, step)
    assert seen == [(2, 1), (3, 2)]
    assert result["converged"] is True
    np.testing.assert_array_equal(result["elbo"], [10])


def test_block_ascent_rolls_back_mutation_and_reports_decrease(caplog):
    initial = {"elbo": np.array([5.0])}

    def reject(candidate, data, iteration):
        candidate["elbo"][0] -= 2
        return {"model": candidate}

    with caplog.at_level("INFO", logger="susie_rs"):
        result = sr.block_coordinate_ascent(initial, None, reject, verbose=True)
    np.testing.assert_array_equal(result["elbo"], [5])
    np.testing.assert_array_equal(initial["elbo"], [5])
    assert result["converged"] is True
    assert "rejecting update and stopping" in caplog.text


def test_block_ascent_relative_tolerance_and_exhaustion():
    def step(model, data, iteration):
        return {"model": {"elbo": model["elbo"] + data}}

    assert sr.block_coordinate_ascent({"elbo": np.array([1000.0])}, 0.5, step)["converged"]
    with pytest.warns(sr.SusieWarning, match="did not converge in 2"):
        result = sr.block_coordinate_ascent({"elbo": np.array([1.0])}, 2, step, max_iter=2)
    assert result["converged"] is False
