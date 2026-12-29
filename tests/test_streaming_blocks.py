"""Compare the completed streaming windows with independent, direct FFTs."""
import numpy as np
import pytest

from pyspod.spod.streaming import Streaming


@pytest.mark.parametrize("length, overlap, nt", [
    (8, 0, 32),     # adjacent windows, exact fit
    (9, 25, 38),    # rounded overlap, one sample short of another window
    (8, 50, 28),    # a slot restarts on the very next sample
    (8, 75, 23),    # four concurrent sums, incomplete tail
    (7, 85, 16),    # stride one
    (64, 50, 1000), # 30 windows ending at sample 991
])
def test_streaming_blocks(length, overlap, nt, tmp_path):
    step = length - int(np.ceil(length * overlap / 100))
    starts = range(0, nt - length + 1, step)
    data = np.random.default_rng(17).normal(size=(nt, len(starts) + 8))
    params = dict(n_dft=length, overlap=overlap, time_step=1, n_space_dims=1,
                  n_variables=1, mean_type="longtime", savedir=str(tmp_path))
    fit = Streaming(params=params).fit(data_list=data)
    assert fit.n_blocks == len(starts)

    # With no truncation the modes must span every Fourier realization.
    # Use the running mean available at the end of each streaming window.
    window = np.hamming(length)[:, None]
    blocks = []
    for start in starts:
        end = start + length
        centered = data[start:end] - data[:end].mean(axis=0)
        blocks.append(np.fft.rfft(window * centered, axis=0))
    for f, spectra in enumerate(np.stack(blocks, axis=-1)):
        modes = fit.get_modes_at_freq(freq_idx=f).reshape(data.shape[1], -1)
        projected = modes @ (modes.conj().T @ spectra)
        np.testing.assert_allclose(projected, spectra, rtol=1e-10, atol=1e-10)
