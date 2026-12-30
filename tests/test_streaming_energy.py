"""Streaming SPOD energy and initialization checks."""
from pathlib import Path

import numpy as np
import pytest

from pyspod.spod.standard import Standard
from pyspod.spod.streaming import Streaming


@pytest.mark.parametrize("mean_type", ["longtime", "zero", "blockwise"])
@pytest.mark.parametrize("normalize", [False, True])
def test_streaming_weighted_energy(mean_type, normalize, tmp_path):
    """Reconstruct each weighted cross-spectral matrix from the saved modes."""
    data = np.random.default_rng(12).normal(size=(26, 9))
    data += np.arange(len(data))[:, None] / 10
    if normalize:
        data[:8, 0] = 3  # Guard zero variance in only the first block.
    weights = np.linspace(0.5, 2, data.shape[1])
    params = dict(n_dft=8, overlap=50, time_step=1, n_space_dims=1,
                  n_variables=1, mean_type=mean_type, normalize_data=normalize,
                  savedir=str(tmp_path))
    metric = dict(weights=weights[:, None], weights_name="linear")
    fit = Streaming(params=params, weights=metric).fit(data_list=data)
    output = Path(fit.savedir_sim)
    with np.load(output / "eigs_freq.npz") as results:
        np.testing.assert_array_equal(results["eigs"], fit.eigs)
    np.testing.assert_allclose(np.load(output / "ltm_modes.npy").ravel(),
                               data.mean(axis=0))

    window = np.hamming(8)[:, None]
    blocks = []
    for start in range(0, len(data) - 7, 4):
        end = start + 8
        block = data[start:end].copy()
        if mean_type == "longtime":
            block -= data[:end].mean(axis=0)
        elif mean_type == "blockwise":
            block -= block.mean(axis=0)
        if normalize:
            variance = block.var(axis=0, ddof=1)
            block /= np.where(variance < 4 * np.finfo(float).eps, 1, variance)
        blocks.append(np.fft.rfft(window * block, axis=0) / window.sum())

    sqrt_w = np.sqrt(weights)[:, None]
    for f, spectra in enumerate(np.stack(blocks, axis=-1)):
        q = sqrt_w * spectra
        expected = (q @ q.conj().T) / len(blocks)
        if f not in (0, 4):
            expected *= 2
        modes = fit.get_modes_at_freq(freq_idx=f)[:, 0, :]
        u = sqrt_w * modes
        actual = (u * fit.eigs[f]) @ u.conj().T
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(len(blocks)), atol=1e-12)


@pytest.mark.parametrize("length, full", [(8, True), (9, False)])
def test_streaming_matches_batch_energy(length, full, tmp_path):
    data = np.random.default_rng(8).normal(size=(43, 12))
    params = dict(n_dft=length, overlap=25, time_step=1, n_space_dims=1,
                  n_variables=1, mean_type="blockwise", fullspectrum=full)

    def fit(solver):
        directory = str(tmp_path / solver.__name__)
        return solver(params=dict(params, savedir=directory)).fit(data_list=data)

    stream = fit(Streaming)
    batch = fit(Standard)
    np.testing.assert_allclose(stream.eigs, batch.eigs, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("n_modes", [1, 3])
def test_streaming_dependent_blocks(n_modes, tmp_path):
    """The first block is zero. Later columns are all collinear."""
    data = np.zeros((32, 4))
    direction = np.array([1., -2., 3., 1.])
    data[8::8] = np.array([1., 2., -3.])[:, None] * direction
    params = dict(n_dft=8, time_step=1, n_space_dims=1, n_variables=1,
                  mean_type="zero", n_modes_save=n_modes, savedir=str(tmp_path))
    fit = Streaming(params=params).fit(data_list=data)
    window = np.hamming(8)
    energy = (1 + 4 + 9) * (direction @ direction) * (window[0] / window.sum())**2 / 4
    np.testing.assert_allclose(fit.eigs[:, 0], energy * np.array([1, 2, 2, 2, 1]))
    np.testing.assert_allclose(fit.eigs[:, 1:], 0, atol=1e-14)
    for f in range(fit.n_freq):
        modes = fit.get_modes_at_freq(freq_idx=f)
        assert np.isfinite(modes).all()
        np.testing.assert_allclose(np.linalg.norm(modes[..., 0]), 1.0)


def test_streaming_single_mode_truncation(tmp_path):
    """A new direction can replace the retained mode, even in single precision."""
    data = np.zeros((24, 2))
    data[::8] = [[2., 0.], [0., 3.], [0., 1.]]
    params = dict(n_dft=8, time_step=1, n_space_dims=1, n_variables=1,
                  mean_type="zero", n_modes_save=1, dtype="single",
                  savedir=str(tmp_path))
    fit = Streaming(params=params).fit(data_list=data)
    window = np.hamming(8)
    expected = (9 + 1) * (window[0] / window.sum())**2 / 3
    np.testing.assert_allclose(fit.eigs[:, 0], expected * np.array([1, 2, 2, 2, 1]),
                               rtol=1e-6)
    np.testing.assert_allclose(abs(fit.get_modes_at_freq(0)).ravel(), [0, 1],
                               atol=1e-6)
