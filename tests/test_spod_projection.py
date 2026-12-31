"""Check the projection in physical space, including non-unique coefficients."""
import numpy as np
import pytest

from pyspod.spod import utils
from pyspod.spod.standard import Standard


@pytest.mark.parametrize("svd", [False, True])
@pytest.mark.parametrize("count", [2, 9])
def test_single_precision_projection(tmp_path, svd, count):
    data = np.random.default_rng(1347).normal(size=(40, 17)).astype(np.float32)
    params = dict(n_dft=8, overlap=50, n_space_dims=1, n_variables=1,
                  time_step=1., mean_type="blockwise", dtype="single",
                  n_modes_save=count, savedir=str(tmp_path))
    w = np.linspace(.5, 1.5, 17, dtype=np.float32)
    model = Standard(params, weights=dict(weights=w[:, None], weights_name="linear")).fit(data)
    path, folder = utils.compute_coeffs_op(
        data, model.savedir_sim, dtype="single", svd=svd)
    assert np.load(path).dtype == np.complex64
    field, _ = utils.compute_reconstruction(folder, time_idx='all')
    modes = np.column_stack([model.get_modes_at_freq(k)[:, 0, :] for k in range(5)])
    basis = modes.astype(np.complex128)
    scale = np.sqrt(w.astype(float))[:, None]
    centered = data - data.mean(axis=0)
    coeffs, _, rank, _ = np.linalg.lstsq(
        scale * basis, scale * centered.T, rcond=None)
    assert rank == min(basis.shape)
    expected = (basis @ coeffs).T
    fluctuation = np.load(field)[..., 0] - data.mean(axis=0)
    np.testing.assert_allclose(fluctuation, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("svd", [False, True])
def test_redundant_columns_across_spatial_chunks(svd):
    rng = np.random.default_rng(561)
    v = rng.normal(size=(4097, 2)).astype(np.complex64)
    v[4096] *= 100
    phi = np.column_stack([v, v[:, 0], v[:, 1]])
    data = v.real.T.copy()
    result = utils._oblique_projection(
        phi, np.ones((4097, 1), np.float32), data, 1e-10, svd=svd, dtype="single")
    np.testing.assert_allclose(result, np.vstack([np.eye(2), np.eye(2)]) / 2,
                               atol=1e-6)
