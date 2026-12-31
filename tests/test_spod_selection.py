"""Public coefficient selectors should map to the original fitted modes."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from pyspod.spod import utils
from pyspod.spod.standard import Standard


@pytest.fixture
def fit(tmp_path):
    data = np.random.default_rng(817).normal(size=(40, 17))
    params = dict(n_dft=8, time_step=1., n_space_dims=1, n_variables=1,
                  n_modes_save=3, savedir=str(tmp_path))
    return Standard(params).fit(data), data


@pytest.mark.parametrize("method", ["op", "conv"])
@pytest.mark.parametrize("options,bins,modes", [
    (dict(freq_idx=[4, 1], modes_idx=np.array([2, 0])), [4, 1], [2, 0]),
    (dict(freq_idx=2, modes_idx=1), [2], [1]),
    (dict(T_lb=4., T_ub=8., modes_idx=[1]), [1, 2], [1]),
])
def test_selected_projection(fit, method, options, bins, modes):
    model, data = fit
    fn = getattr(utils, 'compute_coeffs_' + method)
    file, folder = fn(data, model.savedir_sim, **options)
    with open(Path(folder) / 'params_coeffs.yaml') as stream:
        info = yaml.load(stream, Loader=yaml.FullLoader)
    assert info['freq_idx'] == bins and info['modes_idx'] == modes
    assert (info['n_freq_r'], info['n_modes_r']) == (len(bins), len(modes))
    phi = np.stack([model.get_modes_at_freq(k)[:, 0, :][:, modes] for k in bins])
    mean = data.mean(axis=0)
    x = data - mean
    coeffs = np.load(file)
    if method == 'op':
        basis = np.column_stack(phi)
        expected = np.linalg.lstsq(basis, x.T, rcond=None)[0]
        np.testing.assert_allclose(coeffs, expected, atol=1e-12)
        field = basis @ expected[:, 16]
    else:
        block = np.fft.rfft(x[12:20] * np.hamming(8)[:, None], axis=0)
        expected = np.stack([p.conj().T @ block[k] for p, k in zip(phi, bins)])
        np.testing.assert_allclose(coeffs[:, 16], expected, atol=1e-12)
        field = sum(p @ a for p, a in zip(phi, expected))
    path, _ = utils.compute_reconstruction(folder, [16])
    np.testing.assert_allclose(np.load(path)[0, :, 0], field + mean, atol=1e-12)


def test_class_selection_and_orthogonality(fit):
    model, data = fit
    file, _ = model.compute_coeffs_op(data, model.savedir_sim, freq_idx=3, modes_idx=1)
    assert np.load(file).shape == (1, len(data))
    flag, overlap = utils.check_orthogonality(model.savedir_sim, 0, 2, 3)
    assert flag and np.isscalar(overlap)
    _, matrix = utils.check_orthogonality(model.savedir_sim, [0], [2], [3])
    np.testing.assert_allclose(matrix, [[overlap]], atol=1e-12)


@pytest.mark.parametrize("options", [
    dict(freq_idx=[5]), dict(modes_idx=-1), dict(modes_idx=[]), dict(freq_idx=1.5),
    dict(T_lb=1.), dict(T_lb=4., T_ub=2.), dict(freq_idx=0, T_lb=1., T_ub=2.),
])
def test_invalid_selection(fit, options):
    model, data = fit
    with pytest.raises(ValueError, match='(freq_idx|modes_idx|T_lb)'):
        utils.compute_coeffs_op(data, model.savedir_sim, **options)
