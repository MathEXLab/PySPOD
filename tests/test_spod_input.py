"""Reject complex snapshots before any conversion to real storage."""
import h5py
import numpy as np
import pytest
import xarray as xr

from pyspod.spod import utils
from pyspod.spod.standard import Standard
from pyspod.spod.streaming import Streaming
from pyspod.utils import reader


@pytest.mark.parametrize("solver", [Standard, Streaming])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_complex_snapshots(tmp_path, solver, full, split):
    params = dict(n_space_dims=1, n_variables=1, time_step=1., n_dft=8,
                  fullspectrum=full, savedir=str(tmp_path))
    x = np.ones((24, 6), dtype=np.complex64)
    x[-1] *= 1j
    source = [x[:12].real, x[12:]] if split else x
    with pytest.raises(ValueError, match="complex input"):
        solver(params).fit(source)
    assert not list(tmp_path.iterdir())


def test_complex_modes_and_coefficients_remain_supported(tmp_path):
    params = dict(n_space_dims=1, n_variables=1, time_step=1., n_dft=8,
                  n_modes_save=2, fullspectrum=True, savedir=str(tmp_path))
    x = np.random.default_rng(27).normal(size=(32, 9))
    fit = Standard(params).fit(x)
    assert fit.n_freq == 8
    assert np.any(fit.get_modes_at_freq(1).imag)
    for method in (utils.compute_coeffs_op, utils.compute_coeffs_conv):
        with pytest.raises(ValueError, match="complex input"):
            method(x.astype(complex), fit.savedir_sim)
        file, folder = method(x, fit.savedir_sim)
        c = np.load(file)
        assert np.iscomplexobj(c)
        path, _ = utils.compute_reconstruction(folder, [6], coeffs=c)
        assert np.isfinite(np.load(path)).all()


def test_all_netcdf_variables_checked(monkeypatch, tmp_path):
    # Inspect all requested variables without requiring a complex NetCDF backend.
    filename = tmp_path / "input.nc"
    filename.touch()
    def dataset(*args, **kwargs):
        return xr.Dataset({"u": ("t", np.ones(12, dtype=int)),
                           "v": ("t", np.ones(12, dtype=complex))})
    monkeypatch.setattr(xr, "open_dataset", dataset)
    assert not reader._inspect_file_metadata(filename, ["u"])[1]
    assert reader._inspect_file_metadata(filename, ["u", "v"])[1]


def test_complex_matlab_snapshot_on_another_rank(tmp_path):
    mpi = pytest.importorskip("mpi4py.MPI")
    comm = mpi.COMM_WORLD
    paths = comm.bcast([str(tmp_path / f"{k}.mat") for k in range(3)], root=0)
    if comm.rank == 0:
        for k, path in enumerate(paths):
            with h5py.File(path, "w") as f:
                f["q"] = np.ones((1, 2, 3, 4), dtype=complex if k == 2 else float)
    comm.Barrier()
    source = reader.reader_mat(paths, 3, np.float64, comm, 1)
    with pytest.raises(ValueError, match="complex input"):
        source.get_data_for_time(0, 3)
