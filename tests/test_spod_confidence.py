"""Equal-tailed SPOD confidence intervals in memory and on disk."""
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from pyspod.spod.standard import Standard
from pyspod.spod.streaming import Streaming


@pytest.mark.parametrize("solver", [Standard, Streaming])
@pytest.mark.parametrize("level", [None, 0.90, 0.99])
def test_spod_confidence_bounds(solver, level, tmp_path):
    data = np.random.default_rng(23).normal(size=(124, 35))
    params = dict(n_dft=8, overlap=50, time_step=1, n_space_dims=1,
                  n_variables=1, n_modes_save=3, savedir=str(tmp_path))
    if level is not None:
        params["conf_level"] = level
    fit = solver(params=params).fit(data_list=data)
    assert fit.n_blocks == 30
    # Use the number of windows even when streaming retains just three modes.
    dof = 2 * fit.n_blocks
    tail = (1 - (0.95 if level is None else level)) / 2
    lower = fit.eigs * dof / chi2.ppf(1 - tail, dof)
    upper = fit.eigs * dof / chi2.ppf(tail, dof)
    with np.load(Path(fit.savedir_sim) / "eigs_freq.npz") as results:
        np.testing.assert_array_equal(results["eigs"], fit.eigs)
        for key, expected in [("eigs_c_l", lower), ("eigs_c_u", upper)]:
            assert results[key].shape == fit.eigs.shape
            np.testing.assert_allclose(results[key], expected, rtol=1e-12)
    np.testing.assert_allclose(fit._eigs_c[..., 0], lower, rtol=1e-12)
    np.testing.assert_allclose(fit._eigs_c[..., 1], upper, rtol=1e-12)


@pytest.mark.parametrize("level", [-0.1, 0, 1, 1.1, np.nan])
def test_invalid_confidence_level(level):
    params = dict(n_dft=8, time_step=1, n_space_dims=1, n_variables=1,
                  conf_level=level)
    with pytest.raises(ValueError, match="conf_level"):
        Standard(params=params)
