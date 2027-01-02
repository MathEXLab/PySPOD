"""Default and explicit reconstruction times for both coefficient layouts."""
import numpy as np
import pytest

from pyspod.pod import utils as pod
from pyspod.spod import utils as spod


@pytest.fixture(params=["pod", "spod", "convolution"])
def reconstruct(request, tmp_path):
    method = pod if request.param == "pod" else spod
    modes = np.array([[[2.]]])
    if request.param == "convolution":
        modes = modes[..., None]
    np.save(tmp_path / "modes_r.npy", modes)
    np.save(tmp_path / "ltm.npy", np.array([[3.]]))
    (tmp_path / "params_coeffs.yaml").write_text("max_axis: 0\n")

    def run(nt, **kwargs):
        coeffs = np.arange(nt, dtype=float)[None, :]
        if request.param == "convolution":
            coeffs = coeffs[..., None]
        path, _ = method.compute_reconstruction(str(tmp_path), coeffs=coeffs, **kwargs)
        return np.load(path)

    return run


@pytest.mark.parametrize("nt, indices", [
    (1, [0]), (2, [0, 1]), (3, [0, 1, 2]), (6, [0, 3, 5]), (7, [0, 3, 6]),
])
def test_default_preview(reconstruct, nt, indices):
    expected = (2 * np.array(indices) + 3)[:, None, None]
    np.testing.assert_array_equal(reconstruct(nt, time_idx=None), expected)
    np.testing.assert_array_equal(reconstruct(nt), expected)


def test_explicit_times(reconstruct):
    for selection, indices in [("all", range(6)), ("half", [0, 2, 4]),
                               ([4, 2, 4], [4, 2, 4])]:
        expected = (2 * np.array(indices) + 3)[:, None, None]
        np.testing.assert_array_equal(reconstruct(6, time_idx=selection), expected)


def test_empty_history(reconstruct):
    with pytest.raises(ValueError, match="at least one snapshot"):
        reconstruct(0)


def test_pod_preview_uses_requested_folder(tmp_path):
    from pyspod.pod.standard import Standard

    data = np.random.default_rng(551).normal(size=(10, 3, 5))
    params = dict(n_space_dims=2, n_variables=1, time_step=1, n_modes_save=3,
                  savedir=str(tmp_path))
    model = Standard(params).fit(data)
    model.compute_coeffs_op(data, model._savedir_sim)
    other = data[:1] + 100
    _, folder = pod.compute_coeffs_op(other, model._savedir_sim, savedir="other")
    path, used = model.compute_reconstruction(folder)
    assert used == folder
    np.testing.assert_allclose(np.load(path), other[..., None])
