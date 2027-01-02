"""Check saved Fourier blocks independently of the SPOD eigensolver."""
from pathlib import Path

import numpy as np
import pytest

from pyspod.spod.standard import Standard


@pytest.mark.parametrize("nv", [1, 2])
def test_fft_cache_round_trip(nv, tmp_path, monkeypatch):
    x = np.random.default_rng(37).normal(size=(20, 3, 5, nv))
    params = dict(n_dft=8, overlap=50, time_step=1., n_space_dims=2,
                  n_variables=nv, n_modes_save=2, mean_type="blockwise",
                  savedir=str(tmp_path))
    fresh = Standard(dict(params, savefft=True)).fit(x.copy())
    cache = Path(fresh.savedir_sim) / "blocks"
    window = np.hamming(8)[:, None, None, None]
    for i, start in enumerate(range(0, 13, 4)):
        block = x[start:start+8]
        centered = block - block.mean(axis=0)
        expected = np.fft.rfft(centered * window, axis=0) / window.sum()
        for f, values in enumerate(expected):
            saved = np.load(cache / f"fft_block{i:08d}_freq{f:08d}.npy")
            np.testing.assert_allclose(saved, values[..., 0] if nv == 1 else values,
                                       rtol=1e-13, atol=1e-14)

    def unexpected_recompute(*args):
        pytest.fail("A complete FFT cache must be read without recomputing blocks")

    monkeypatch.setattr(Standard, "_compute_blocks", unexpected_recompute)
    cached = Standard(dict(params, reuse_blocks=True, savefft=False)).fit(x.copy())
    np.testing.assert_array_equal(cached.eigs, fresh.eigs)
