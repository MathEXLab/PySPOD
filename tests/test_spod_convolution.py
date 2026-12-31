from pathlib import Path

import numpy as np
import pytest

from pyspod.spod import utils
from pyspod.spod.standard import Standard
from pyspod.spod.streaming import Streaming


@pytest.mark.parametrize("solver", [Standard, Streaming])
@pytest.mark.parametrize("count", [1, 3])
def test_convolution_basis_and_reconstruction(tmp_path, solver, count):
    """A coefficient must multiply the original mode at that spatial point."""
    data = np.random.default_rng(98).normal(size=(40, 7, 2))
    params = dict(n_dft=8, overlap=50, time_step=1., n_space_dims=1,
                  n_variables=2, mean_type="blockwise", n_modes_save=count,
                  savedir=str(tmp_path))
    model = solver(params).fit(data)
    file, folder = utils.compute_coeffs_conv(data, model.savedir_sim)
    coeffs = np.load(file)
    modes = np.stack([model.get_modes_at_freq(k) for k in range(5)], axis=-2)
    assert coeffs.shape == (5, len(data), count)
    np.testing.assert_array_equal(np.load(Path(folder) / "modes_r.npy"), modes)

    times = [7, 18, 29]
    mean = data.mean(axis=0)
    for t in times:
        block = (data[t-4:t+4] - mean) * np.hamming(8)[:, None, None]
        spectrum = np.fft.rfft(block, axis=0)
        for k, value in enumerate(spectrum):
            expected = [np.vdot(modes[..., k, m], value) for m in range(count)]
            np.testing.assert_allclose(coeffs[k, t], expected, atol=1e-12)
    path, _ = utils.compute_reconstruction(folder, time_idx=times)
    expected = np.einsum("xvfm,ftm->txv", modes, coeffs[:, times])
    np.testing.assert_allclose(np.load(path), expected + mean, atol=1e-12)
