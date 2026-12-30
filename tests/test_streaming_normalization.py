"""Check streaming normalization against full-data and direct FFT references."""
from pathlib import Path

import numpy as np
import pytest

from pyspod.spod.standard import Standard
from pyspod.spod.streaming import Streaming
from pyspod.utils.reader import reader_1stage


@pytest.mark.parametrize("nv, normalize_data, normalize_weights", [
    (1, True, False), (1, False, True), (1, True, True),
    (2, False, True), (2, True, True),
])
def test_normalization_matches_batch(nv, normalize_data, normalize_weights,
                                     monkeypatch, tmp_path):
    data = np.random.default_rng(8).normal(size=(36, 13, nv))
    data *= np.arange(1, nv + 1)
    data[0] = 0  # No spatial variance in the first snapshot.
    data[-1] += 5  # Outside the last complete window, still part of the variance.
    weights = np.linspace(0.5, 2, 13 * nv).reshape(13, nv)
    weights[0] = 0  # Some quadrature rules exclude boundary points.
    params = dict(n_dft=9, overlap=40, time_step=1, n_space_dims=1,
                  n_variables=nv, mean_type="blockwise",
                  normalize_data=normalize_data, normalize_weights=normalize_weights)

    metric = dict(weights=weights.copy(), weights_name="linear")

    def fit(solver):
        settings = dict(params, savedir=str(tmp_path / solver.__name__))
        return solver(settings, weights=metric).fit(np.split(data, [7, 23]))

    batch = fit(Standard)
    reads = []
    get_data = reader_1stage.get_data

    def read(self, ts=None):
        assert ts is not None
        reads.append(ts)
        return get_data(self, ts)

    monkeypatch.setattr(reader_1stage, "get_data", read)
    stream = fit(Streaming)
    np.testing.assert_array_equal(metric["weights"], weights)
    expected = weights / data.var(axis=(0, 1)) if normalize_weights else weights
    np.testing.assert_allclose(np.load(Path(stream.savedir_sim) / "weights.npy"),
                               expected, rtol=1e-12)
    np.testing.assert_allclose(stream.eigs, batch.eigs, rtol=1e-10, atol=1e-13)
    modes = stream.get_modes_at_freq(2)
    assert np.isfinite(modes).all()
    np.testing.assert_array_equal(modes[0], 0)
    # A scalar correction and block normalization both allow one-pass input.
    if nv == 1 or not normalize_weights:
        assert reads == list(range(len(data)))
    else:
        assert reads == list(range(len(data))) + list(range(1, len(data)))


@pytest.mark.parametrize("nv", [1, 2])
def test_constant_variable_weight_normalization(nv, tmp_path):
    data = np.random.default_rng(32).normal(size=(24, 7, nv))
    data[..., -1] = 0.1
    params = dict(n_dft=8, time_step=1, n_space_dims=1, n_variables=nv,
                  normalize_weights=True, savedir=str(tmp_path))
    with pytest.raises(ValueError, match="normalize_weights"):
        Streaming(params).fit(data)


@pytest.mark.parametrize("solver, mean_type", [
    (Standard, "blockwise"), (Streaming, "blockwise"), (Streaming, "longtime"),
])
def test_normalized_single_precision(solver, mean_type, tmp_path):
    """Small fluctuations on a large offset must survive centering."""
    data = (4 + 1e-4 * np.random.default_rng(42).normal(size=(48, 12))).astype("f4")
    params = dict(n_dft=16, overlap=50, time_step=1, n_space_dims=1,
                  n_variables=1, normalize_data=True, mean_type=mean_type,
                  dtype="single", savedir=str(tmp_path))
    fit = solver(params).fit(data)

    # Use the same float32 samples in a direct double-precision calculation.
    x = data.astype(float)
    window = np.hamming(16)[:, None]
    energies = []
    for end in range(16, len(x) + 1, 8):
        block = x[end-16:end]
        mean = (block if mean_type == "blockwise" else x[:end]).mean(axis=0)
        y = (block - mean) / block.var(axis=0, ddof=1)
        coeffs = np.fft.rfft(y * window, axis=0) / window.sum()
        energies.append((abs(coeffs)**2).sum(axis=1))
    expected = np.mean(energies, axis=0)
    expected[1:-1] *= 2
    np.testing.assert_allclose(fit.eigs.sum(axis=1), expected, rtol=1e-5)
