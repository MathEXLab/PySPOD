"""Numerical rank, repeated energies and validation of the spatial metric."""
import numpy as np
import pytest

from pyspod.spod import utils
from pyspod.spod.standard import Standard


def fit(data, tmp_path, **options):
    params = dict(n_dft=8, time_step=1., n_variables=1, n_space_dims=1,
                  overlap=0, mean_type="zero", savedir=str(tmp_path))
    params.update(options)
    return Standard(params).fit(data)


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("rank", [0, 1])
def test_unresolved_modes_are_zero(tmp_path, precision, rank):
    x = np.zeros((32, 11))
    x[::8] = rank * np.array([1., -2., 3., 0.])[:, None] * np.arange(1., 12.)
    model = fit(x, tmp_path, dtype=precision)
    assert np.isfinite(model.eigs).all()
    np.testing.assert_array_equal(model.eigs[:, rank:], 0)
    for k in range(model.n_freq):
        phi = model.get_modes_at_freq(k)[:, 0, :]
        assert phi.shape == (11, 4)
        np.testing.assert_array_equal(phi[:, rank:], 0)
        if rank:
            np.testing.assert_allclose(np.linalg.norm(phi[:, 0]), 1, rtol=2e-6)
    _, folder = utils.compute_coeffs_op(x, model.savedir_sim)
    path, _ = utils.compute_reconstruction(folder, time_idx='all')
    np.testing.assert_allclose(np.load(path)[..., 0], x, atol=1e-5)


@pytest.mark.parametrize("scale", [1., 1.e-12])
def test_equal_energies_form_orthonormal_basis(tmp_path, scale):
    # Each block contributes one impulse with an orthogonal spatial pattern.
    q, _ = np.linalg.qr(np.random.default_rng(94).normal(size=(17, 4)))
    data = np.zeros((32, 17))
    data[3::8] = scale * q.T
    model = fit(data, tmp_path)
    gain = np.hamming(8)[3] / np.hamming(8).sum()
    for k, fold in enumerate([1, 2, 2, 2, 1]):
        phi = model.get_modes_at_freq(k)[:, 0, :]
        energy = fold * (gain * scale)**2 / 4
        np.testing.assert_allclose(phi.conj().T @ phi, np.eye(4), atol=1e-12)
        # This test allows arbitrary phases and rotations within the eigenspace.
        csd = (phi * (model.eigs[k] / energy)) @ phi.conj().T
        np.testing.assert_allclose(csd, q @ q.T, atol=1e-12)


@pytest.mark.parametrize("value", [0., .1, 4.])
def test_zero_variance_in_one_variable(tmp_path, value):
    data = np.random.default_rng(57).normal(size=(32, 11, 2))
    data[..., 1] = value
    with pytest.raises(ValueError, match="normalize_weights.*variance"):
        fit(data, tmp_path, n_variables=2, normalize_weights=True)
