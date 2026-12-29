"""Check real-data SPOD bin energies against a separate spectral estimator."""
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import welch

from pyspod.spod.standard import Standard
from pyspod.spod.streaming import Streaming


@pytest.mark.parametrize("solver", [Standard, Streaming])
@pytest.mark.parametrize("length", [8, 9])
@pytest.mark.parametrize("full", [False, True])
def test_spod_bin_energies(solver, length, full, tmp_path):
    """With all modes, the sum at each bin is the trace of the spectrum."""
    data = np.random.default_rng(16).normal(size=(4 * length, 7))
    params = dict(n_dft=length, time_step=0.2, n_space_dims=1, n_variables=1,
                  mean_type="blockwise", overlap=0, fullspectrum=full,
                  savedir=str(tmp_path))
    fit = solver(params=params).fit(data_list=data)
    _, spectrum = welch(data, fs=5., window=np.hamming(length), nperseg=length,
                        noverlap=0, detrend="constant", return_onesided=not full,
                        scaling="spectrum", axis=0)
    expected = spectrum.sum(axis=1)
    np.testing.assert_allclose(fit.eigs.sum(axis=1), expected, rtol=1e-12)
    with np.load(Path(fit.savedir_sim) / "eigs_freq.npz") as results:
        np.testing.assert_array_equal(results["eigs"], fit.eigs)
    if full:
        np.testing.assert_allclose(fit.eigs[1:], fit.eigs[:0:-1],
                                   rtol=1e-11, atol=1e-13)
