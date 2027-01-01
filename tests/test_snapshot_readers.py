"""Snapshot access through the public solvers and the two-stage NetCDF reader."""
import numpy as np
import pytest
import xarray as xr

from pyspod.pod.standard import Standard as POD
from pyspod.spod.standard import Standard as SPOD
from pyspod.spod.streaming import Streaming
from pyspod.utils.reader import reader_2stage


@pytest.mark.parametrize("solver", [POD, SPOD, Streaming])
def test_get_data_variable_axis(solver, tmp_path):
    params = dict(n_space_dims=2, n_variables=1, time_step=1, n_dft=4,
                  savedir=str(tmp_path))
    model = solver(params)
    values = np.arange(60).reshape(5, 3, 4)
    field = xr.DataArray(values, dims=("time", "y", "x"))
    expected = values[1:4, ..., None]
    for source in (field, values, field.expand_dims(variable=1, axis=-1)):
        np.testing.assert_array_equal(model.get_data(source, 1, 4), expected)


@pytest.mark.parametrize("indexed", [False, True], ids=["implicit", "indexed"])
def test_netcdf_time_intervals(tmp_path, indexed):
    mpi = pytest.importorskip("mpi4py.MPI")
    values = np.arange(12 * 3 * 2, dtype=float).reshape(12, 3, 2)
    paths = []
    for i, block in enumerate(np.split(values, [5])):
        path = tmp_path / f"input-{i}.nc"
        coords = {"t": 10 + 2 * np.arange(len(block))} if indexed else {}
        xr.Dataset({"u": (("t", "x"), block[..., 0]),
                    "v": (("t", "x"), block[..., 1])}, coords=coords).to_netcdf(path)
        paths.append(str(path))

    reader = reader_2stage(paths, 1, np.float64, mpi.COMM_SELF, 2, ["u", "v"])
    # Include a read spanning files and single snapshots on both sides of the split.
    for start, stop in [(0, 12), (2, 8), (4, 5), (5, 6), (11, 12)]:
        np.testing.assert_array_equal(reader.get_data_for_time(start, stop),
                                      values[start:stop])
