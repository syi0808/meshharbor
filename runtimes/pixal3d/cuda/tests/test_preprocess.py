import math

import numpy as np
from PIL import Image
import pytest

from pixalcuda.preprocess import camera_from_fov, prepare_image


def test_foreground_is_centered_and_background_colors_are_hidden(tmp_path):
    pixels = np.zeros((80, 200, 4), dtype=np.uint8)
    pixels[..., :3] = 255
    pixels[20:60, 150:190] = (200, 100, 50, 255)
    Image.fromarray(pixels).save(tmp_path / "input.png")
    image = prepare_image(tmp_path / "input.png")
    assert image.mode == "RGB" and image.size == (44, 44)
    prepared = np.asarray(image)
    assert (prepared[2:42, 2:42] == (200, 100, 50)).all()
    assert prepared.sum() == 40 * 40 * 350


def test_an_empty_image_is_rejected(tmp_path):
    Image.new("RGBA", (8, 8)).save(tmp_path / "empty.png")
    with pytest.raises(ValueError, match="no foreground"):
        prepare_image(tmp_path / "empty.png")


def test_camera_distance_fits_the_cube_to_the_image():
    camera = camera_from_fov(90)
    assert camera == {"camera_angle_x": math.pi / 2, "distance": pytest.approx(0.5), "mesh_scale": 1.0}
    for fov in (0, 151, math.nan):
        with pytest.raises(ValueError, match="between 1 and 150"):
            camera_from_fov(fov)
