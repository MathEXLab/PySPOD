"""Snapshot reads and SPOD fits across in-memory array boundaries."""
from pathlib import Path

import numpy as np
import pytest

from pyspod.spod.standard import Standard
from pyspod.spod.streaming import Streaming
from pyspod.utils.reader import reader_1stage


def test_reader_time_ranges():
    data = np.arange(8 * 5 * 2).reshape(8, 5, 2)
    reader = reader_1stage(np.split(data, [2, 5]), xdim=1, dtype=np.float64,
                           comm=None, nv=2)
    np.testing.assert_array_equal(reader.get_data(), data)
    for i in range(len(data)):
        np.testing.assert_array_equal(reader.get_data(i), data[i:i+1])
    np.testing.assert_array_equal(reader.get_data_for_time(1, 7), data[1:7])


@pytest.mark.parametrize("solver", [Standard, Streaming])
def test_split_series_matches_whole(solver, tmp_path):
    data = np.random.default_rng(42).standard_normal((48, 9, 3))

    def fit(parts, name):
        params = dict(n_dft=8, n_space_dims=2, n_variables=1, time_step=1,
                      n_modes_save=3, overlap=50, savedir=str(tmp_path / name))
        return solver(params=params).fit(data_list=parts)

    whole = fit(data, "whole")
    split = fit(np.split(data, [13, 29]), "split")
    np.testing.assert_array_equal(split.freq, whole.freq)
    np.testing.assert_allclose(split.eigs, whole.eigs, rtol=1e-12)
    for f in range(whole.n_freq):
        filename = f"freq_idx_{f:08d}.npy"
        np.testing.assert_allclose(np.load(Path(split.modes_dir) / filename),
                                   np.load(Path(whole.modes_dir) / filename),
                                   rtol=1e-12, atol=1e-14)


def test_streaming_propagates_read_errors(monkeypatch, tmp_path):
    original = reader_1stage.get_data

    def read(self, ts=None):
        if ts == 11:
            raise OSError("failed to read snapshot")
        return original(self, ts)

    monkeypatch.setattr(reader_1stage, "get_data", read)
    params = dict(n_dft=8, n_space_dims=2, n_variables=1, time_step=1,
                  n_modes_save=3, savedir=str(tmp_path))
    data = np.random.default_rng(7).standard_normal((32, 9, 3))
    with pytest.raises(OSError, match="failed to read snapshot"):
        Streaming(params=params).fit(data_list=data)
