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
