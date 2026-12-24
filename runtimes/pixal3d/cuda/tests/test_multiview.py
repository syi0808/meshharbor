import copy

import numpy as np
from PIL import Image
import pytest
import torch

from pixalcuda.cameras import map_cameras
from pixalcuda.conditioning import build_conditioning, build_multiview_conditioning, project_grid
from pixalcuda.multiview import encode_views, read_views, relative_cameras


def orbit(count):
    return {"frames": [{"image_index": index, "azimuth_degrees": index * 360 / count, "elevation_degrees": 0,
                        "distance": 3.119205, "fov_degrees": 20} for index in range(count)]}


@pytest.fixture
def same_images(tmp_path):
    paths = [tmp_path / f"{index}.png" for index in range(4)]
    for path in paths:
        Image.new("RGBA", (23, 31), (255, 0, 0, 128)).save(path)
    return paths


def test_images_stay_in_the_given_order(tmp_path):
    paths = []
    for index in range(3):
        (tmp_path / str(index)).mkdir()
        paths.append(tmp_path / str(index) / "same-name.png")
        Image.new("RGBA", (12, 20), (index, 80, 100, 180)).save(paths[-1])
    metadata = orbit(3)
    metadata["frames"].reverse()
    views = read_views(paths, metadata)
    assert [image.getpixel((0, 0))[0] for image in views.images] == [0, 1, 2]
    assert [image.size for image in views.images] == [(12, 20)] * 3
    reordered = copy.deepcopy(metadata)
    reordered["frames"].reverse()
    assert read_views(paths, reordered).identity == views.identity
    with pytest.warns(UserWarning, match="View zero"):
        turned = {"frames": [{**frame, "azimuth_degrees": frame["azimuth_degrees"] + 10} for frame in metadata["frames"]]}
        assert read_views(paths, turned).identity != views.identity


def test_unreadable_and_empty_views_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_views([tmp_path / "missing.png"], orbit(1))
    Image.new("RGBA", (12, 20), (255, 0, 0, 0)).save(tmp_path / "empty.png")
    with pytest.raises(ValueError, match="no foreground pixels: empty.png"):
        read_views([tmp_path / "empty.png"], orbit(1))


def test_premultiplication_preserves_calibrated_framing(same_images):
    views = read_views(same_images, orbit(4))
    tensor = views.tensor(0, 32, "cpu")
    assert tensor.shape == (1, 3, 32, 32)
    torch.testing.assert_close(tensor[:, 0], torch.full((1, 32, 32), 128 / 255))
    assert torch.count_nonzero(tensor[:, 1:]) == 0


def test_backbone_cache_is_per_image_not_camera(same_images):
    calls = []

    def encode(image):
        calls.append(image.shape)
        return torch.zeros((1, 9, 8))

    encoded = encode_views(encode, read_views(same_images, orbit(4)), 32, "cpu")
    assert len(calls) == 1 and len(encoded) == 4
    assert encoded[0] is encoded[3]


def test_relative_pose_and_projection_against_independent_numpy_reference():
    rig = map_cameras(orbit(4), 4)
    cameras = relative_cameras(rig)
    coordinates = torch.tensor([[0, 0, 0, 0], [0, 2, 1, 1], [0, 1, 2, 0]])
    for index in range(4):
        camera = {"camera_angle_x": float(rig.camera_angle_x[0, index]), "distance": float(rig.distance[0, index]),
                  "mesh_scale": rig.mesh_scale, "transform_matrix": cameras[index]}
        actual = project_grid(coordinates, 3, 512, camera).numpy()
        spatial = coordinates[:, 1:].numpy().astype(np.float64) - 1
        world = spatial @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) / 2
        points = np.column_stack((world, np.ones(len(world)))) @ np.linalg.inv(cameras[index].astype(np.float64)).T
        focal = 256 / np.tan(camera["camera_angle_x"] / 2)
        pixels = np.column_stack((focal * points[:, 0] / (-points[:, 2] + 1e-8) + 256,
                                  -focal * points[:, 1] / (-points[:, 2] + 1e-8) + 256))
        np.testing.assert_allclose(actual, (pixels + .5) / 256 - 1, atol=1e-6, rtol=1e-5)
    simple = {key: value for key, value in camera.items() if key != "transform_matrix"}
    explicit = {**simple, "transform_matrix": cameras[0]}
    torch.testing.assert_close(project_grid(coordinates, 3, 512, simple), project_grid(coordinates, 3, 512, explicit))


def test_relative_rig_uses_view_zero_frame():
    poses = map_cameras(orbit(4), 4).transform_matrix[0].astype(np.float64)
    rotation = np.array([[0, -1, 0, .5], [1, 0, 0, .2], [0, 0, 1, .1], [0, 0, 0, 1]])
    rig = map_cameras({"camera_angle_x": .4, "frames": [{"transform_matrix": (rotation @ pose).tolist()} for pose in poses]}, 4)
    front = np.array([[1, 0, 0, 0], [0, 0, -1, -rig.distance[0, 0]], [0, 1, 0, 0], [0, 0, 0, 1]])
    expected = np.stack([front @ np.linalg.inv(rig.transform_matrix[0, 0].astype(np.float64)) @ pose
                         for pose in rig.transform_matrix[0]])
    np.testing.assert_allclose(relative_cameras(rig), expected, atol=1e-6)


def test_average_fusion_runs_one_view_at_a_time_and_preserves_texture_target(same_images):
    views = read_views(same_images, orbit(4))
    encoded = tuple(torch.full((1, 9, 8), float(index)) for index in range(4))
    coordinates = torch.tensor([[0, 1, 1, 1], [0, 2, 1, 1]])
    calls = []

    class Projector:
        def project(self, image, features, grid, target):
            assert image.shape[0] == 1 and grid.shape == (2, 2)
            calls.append(target)
            return torch.full((len(grid), features.shape[1]), float(target))

    actual = build_multiview_conditioning(encoded, views, coordinates, 3, 32, "cpu", Projector(), naf_target=1024)
    assert calls == [1024] * 4
    assert actual["global"].shape == (1, 5, 8) and actual["proj"].shape == (1, 2, 16)
    torch.testing.assert_close(actual["global"], torch.full((1, 5, 8), 1.5))
    torch.testing.assert_close(actual["proj"][..., :8], torch.full((1, 2, 8), 1.5))
    torch.testing.assert_close(actual["proj"][..., 8:], torch.full((1, 2, 8), 1024.))
    alone = read_views(same_images[:1], orbit(1))
    single = build_multiview_conditioning(encoded[:1], alone, coordinates, 3, 32, "cpu")
    expected = build_conditioning(encoded[0], alone.tensor(0, 32, "cpu"), coordinates, 3, alone.camera(0))
    torch.testing.assert_close(single["proj"], expected["proj"])
