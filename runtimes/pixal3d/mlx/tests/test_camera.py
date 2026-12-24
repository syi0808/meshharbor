"""Camera placement and the field of view that MoGe-2 estimates."""

import math

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

import moge_mlx
from pixalmlx import torch_checkpoint
from pixalmlx.camera import camera_params, estimate_fov


def distance(fov, mesh_scale=1.0):
    return camera_params(fov, mesh_scale)["distance"]


class TestComputeDistanceFromFov:
    """Test the pure-math distance computation (no PyTorch needed)."""

    def test_default_fov_matches_expected(self):
        """Distance for default 49.1° FOV matches precomputed reference value."""
        default_fov = 0.8575560450553894  # ~49.1 degrees
        actual = distance(default_fov)

        # Precomputed from upstream Pixal3D distance_from_fov() with
        # grid_point=[-1,0,0], mesh_scale=1.0, image_resolution=512
        expected = 1.0937500142266299
        assert abs(actual - expected) < 1e-8, (
            f"Distance {actual} != expected {expected}"
        )

    def test_wider_fov_gives_shorter_distance(self):
        """Wider FOV should result in shorter camera distance."""
        narrow_fov = 0.6  # ~34 degrees
        wide_fov = 1.2    # ~69 degrees

        d_narrow = distance(narrow_fov)
        d_wide = distance(wide_fov)

        assert d_narrow > d_wide, (
            f"Narrow FOV distance ({d_narrow}) should be > wide ({d_wide})"
        )

    def test_mesh_scale_affects_distance(self):
        d1 = distance(0.8, mesh_scale=1.0)
        d2 = distance(0.8, mesh_scale=2.0)

        # Different mesh scales should produce different distances
        assert d1 != d2

    def test_reasonable_fov_range(self):
        """Distances should be positive for reasonable FOV values."""
        for fov_deg in [30, 45, 60, 75, 90]:
            fov_rad = math.radians(fov_deg)
            d = distance(fov_rad)
            assert d > 0, f"Distance should be positive for {fov_deg}° FOV, got {d}"

    def test_extreme_fov_values(self):
        """Very narrow and very wide FOVs should still produce finite results."""
        d_narrow = distance(math.radians(10))
        d_wide = distance(math.radians(120))

        assert math.isfinite(d_narrow)
        assert math.isfinite(d_wide)


@pytest.mark.parametrize("focal", [0.5, 1.2])
def test_estimate_reads_the_normalized_focal_length(monkeypatch, focal):
    class Model:
        def infer(self, pixels):
            assert pixels.shape == (3, 4, 8) and pixels.max().item() == 1.0
            return {"intrinsics": mx.array([[focal, 0, 0.5], [0, 2 * focal, 0.5], [0, 0, 1]])}

    monkeypatch.setattr(moge_mlx, "MoGeModel", Model)
    monkeypatch.setattr(moge_mlx, "load_moge_weights", lambda _model, state, verbose: state["weights"])
    monkeypatch.setattr(torch_checkpoint, "load_state_dict", lambda path: {"weights": path})
    fov = estimate_fov(Image.new("RGB", (8, 4), "white"), "model.pt")
    assert math.tan(fov / 2) == pytest.approx(0.5 / focal, rel=1e-6)


@pytest.mark.parametrize("focal", [0.0, -1.0, math.nan, math.inf])
def test_unusable_estimates_are_errors(monkeypatch, focal):
    model = type("Model", (), {"infer": lambda _self, _pixels: {"intrinsics": mx.array([[focal]])}})
    monkeypatch.setattr(moge_mlx, "MoGeModel", model)
    monkeypatch.setattr(moge_mlx, "load_moge_weights", lambda *_args, **_options: None)
    monkeypatch.setattr(torch_checkpoint, "load_state_dict", lambda _path: {})
    with pytest.raises(ValueError, match="no valid focal length"):
        estimate_fov(Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)), "model.pt")


@pytest.mark.parametrize(("height", "width"), [(74, 74), (512, 512), (60, 90)])
@pytest.mark.parametrize("fov_degrees", [25.0, 49.13, 80.0])
def test_focal_length_of_a_known_camera_is_recovered(height, width, fov_degrees):
    """Points seen by a pinhole camera must give its field of view back."""
    from moge_mlx.model import _recover_focal_shift_np

    aspect = width / height
    diagonal = math.sqrt(1 + aspect**2)
    # The view plane spans the image diagonal, so focal lengths refer to it.
    focal = aspect / diagonal / math.tan(math.radians(fov_degrees) / 2)
    u = np.linspace(-1, 1, width) * aspect / diagonal * (width - 1) / width
    v = np.linspace(-1, 1, height) / diagonal * (height - 1) / height
    u, v = np.meshgrid(u, v)
    depth = np.random.default_rng(0).uniform(1.0, 2.0, u.shape)
    points = np.stack([u * depth / focal, v * depth / focal, depth - 0.3], axis=-1)

    recovered, shift = _recover_focal_shift_np(
        mx.array(points[None].astype(np.float32)),
        mx.ones((1, height, width), dtype=mx.bool_),
        height,
        width,
        aspect,
    )

    assert recovered == pytest.approx(focal, rel=1e-3)
    assert shift == pytest.approx(0.3, abs=2e-3)
