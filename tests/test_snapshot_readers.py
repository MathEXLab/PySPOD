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


@pytest.mark.parametrize("order", [("t", "x", "y"), ("x", "t", "y")])
def test_netcdf_aligns_variables_before_flattening(tmp_path, order):
    mpi = pytest.importorskip("mpi4py.MPI")
    u = np.arange(12 * 3 * 5, dtype=float).reshape(12, 3, 5)
    v = 10 * u + 7
    dims = ("t", "y", "x")
    ds = xr.Dataset({"u": (dims, u), "v": (dims, v)})
    ds["v"] = ds.v.transpose(*order)
    path = tmp_path / "fields.nc"
    ds.to_netcdf(path)
    reader = reader_2stage([str(path)], 2, np.float64, mpi.COMM_SELF, 2, ["u", "v"])
    expected = np.stack((u, v), axis=-1)[2:9].reshape(7, 15, 2)
    np.testing.assert_array_equal(reader.get_data_for_time(2, 9), expected)


def test_netcdf_short_repeated_file(tmp_path):
    mpi = pytest.importorskip("mpi4py.MPI")
    path = tmp_path / "short.nc"
    x = np.arange(6, dtype=float).reshape(2, 3)
    xr.Dataset({"u": (("t", "x"), x)}).to_netcdf(path)
    reader = reader_2stage([str(path)] * 2, 1, np.float64, mpi.COMM_SELF, 1, ["u"])
    expected = np.concatenate([x, x])[..., None]
    np.testing.assert_array_equal(reader.get_data_for_time(0, 4), expected)
    chunks = reader.get_data()
    np.testing.assert_array_equal(np.concatenate([b["v"] for b in chunks.values()]),
                                  expected)


def test_netcdf_incompatible_dimensions(tmp_path):
    mpi = pytest.importorskip("mpi4py.MPI")
    path = tmp_path / "fields.nc"
    x = np.arange(36, dtype=float).reshape(12, 3)
    xr.Dataset({"u": (("t", "x"), x), "v": (("t", "y"), x)}).to_netcdf(path)
    with pytest.raises(ValueError, match="same dimensions"):
        reader_2stage([str(path)], 1, np.float64, mpi.COMM_SELF, 2, ["u", "v"])


def test_netcdf_grid_order_across_files(tmp_path, monkeypatch):
    mpi = pytest.importorskip("mpi4py.MPI")
    from pyspod.utils import reader as module

    x = np.arange(8 * 3 * 3, dtype=float).reshape(8, 3, 3)
    paths = []
    for i, field in enumerate(np.split(x, 2)):
        ds = xr.Dataset({"u": (("t", "y", "x"), field)})
        if i:
            ds = ds.transpose("t", "x", "y")
        path = tmp_path / f"part{i}.nc"
        ds.to_netcdf(path)
        paths.append(str(path))
    reader = reader_2stage(paths, 2, np.float64, mpi.COMM_SELF, 1, ["u"])
    with pytest.raises(ValueError, match="Invalid snapshot interval"):
        reader.get_data_for_time(6, 9)
    expected = x[2:7].reshape(5, 9, 1)
    np.testing.assert_array_equal(reader.get_data_for_time(2, 7), expected)
    # Exercise the count-limited MPI path without allocating gigabytes.
    monkeypatch.setattr(module, "_needs_padding", lambda count: True)
    np.testing.assert_array_equal(reader.get_data_for_time(2, 7), expected)
