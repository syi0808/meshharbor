import math

import numpy as np
import pytest

from pixalcuda.cameras import map_cameras, orbit_camera_pose

FRONT = [[1, 0, 0, 0], [0, 0, -1, -3], [0, 1, 0, 0], [0, 0, 0, 1]]


def orbit(count):
    return {"mesh_scale": 1.0, "frames": [
        {"image_index": index, "azimuth_degrees": index * 360 / count, "elevation_degrees": 0,
         "distance": 3.119205, "fov_degrees": 20} for index in range(count)]}


@pytest.mark.parametrize("count", [1, 2, 3, 5, 17])
def test_cameras_are_mapped_by_index_not_by_frame_order(count):
    metadata = orbit(count)
    metadata["frames"].reverse()
    for frame in metadata["frames"]:
        frame["file_path"] = "../../never-read.png"
    rig = map_cameras(metadata, count)
    assert rig.camera_angle_x.shape == rig.distance.shape == (1, count)
    for index in range(count):
        np.testing.assert_allclose(rig.transform_matrix[0, index],
                                   orbit_camera_pose(index * 360 / count, 0, 3.119205), atol=1e-6)


@pytest.mark.parametrize("indices", [[0, 0, 2], [0, 1, 3], [0, 1, -1], [0, 1, True], [0, 1, "2"], [0, 1, 2.0], [0, 1, None]])
def test_ambiguous_or_incomplete_mapping_is_rejected(indices):
    metadata = orbit(3)
    for frame, index in zip(metadata["frames"], indices):
        if index is None:
            del frame["image_index"]
        else:
            frame["image_index"] = index
    with pytest.raises(ValueError, match="image_index"):
        map_cameras(metadata, 3)


@pytest.mark.parametrize("azimuth,elevation", [(0, 0), (90, 0), (180, 0), (270, 0), (47, 18), (203, -12), (0, 90)])
def test_orbit_camera_is_right_handed_and_looks_at_origin(azimuth, elevation):
    pose = np.array(orbit_camera_pose(azimuth, elevation, 3.0))
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-7)
    np.testing.assert_allclose(pose[:3, 3], pose[:3, 2] * 3, atol=1e-7)


def test_matrices_and_orbits_can_be_mixed_but_not_on_the_same_frame():
    metadata = orbit(2)
    metadata["frames"][0] = {"image_index": 0, "transform_matrix": FRONT, "camera_angle_x": .5}
    rig = map_cameras(metadata, 2)
    np.testing.assert_allclose(rig.camera_angle_x[0], [.5, math.radians(20)])
    np.testing.assert_allclose(rig.distance[0], [3, 3.119205])
    metadata["frames"][0]["azimuth_degrees"] = 0
    with pytest.raises(ValueError, match="not both"):
        map_cameras(metadata, 2)


def test_matrix_frames_share_the_field_of_view_of_the_file():
    metadata = {"camera_angle_x": .4, "frames": [{"transform_matrix": FRONT}, {"transform_matrix": FRONT, "fov_degrees": 30}]}
    np.testing.assert_allclose(map_cameras(metadata, 2).camera_angle_x[0], [.4, math.radians(30)])
    del metadata["camera_angle_x"]
    with pytest.raises(ValueError, match="camera_angle_x"):
        map_cameras(metadata, 2)


@pytest.mark.parametrize("field,value", [("azimuth_degrees", True), ("elevation_degrees", 91),
                                         ("distance", 0), ("distance", float("inf")),
                                         ("fov_degrees", 180), ("fov_degrees", "20")])
def test_invalid_orbit_numbers_are_not_silently_coerced(field, value):
    metadata = orbit(1)
    metadata["frames"][0][field] = value
    with pytest.raises(ValueError):
        map_cameras(metadata, 1)


def test_missing_cameras_count_mismatches_and_fov_ambiguity_fail():
    for metadata, count in (({}, 1), ({"frames": []}, 0), (orbit(2), 1), ([], 1), ({"frames": [1]}, 1)):
        with pytest.raises(ValueError):
            map_cameras(metadata, count)
    metadata = orbit(1)
    del metadata["frames"][0]["distance"]
    with pytest.raises(ValueError, match="camera matrix or"):
        map_cameras(metadata, 1)
    metadata = orbit(1)
    metadata["frames"][0]["camera_angle_x"] = .5
    with pytest.raises(ValueError, match="one finite FOV"):
        map_cameras(metadata, 1)


@pytest.mark.parametrize("field,value", [("camera_angle_x", 0), ("camera_angle_x", 1e-300),
                                         ("mesh_scale", 0), ("mesh_scale", 1e-300), ("mesh_scale", "1")])
def test_invalid_or_overflowing_projections_are_rejected(field, value):
    with pytest.raises(ValueError):
        map_cameras({"camera_angle_x": .4, "frames": [{"transform_matrix": FRONT}], field: value}, 1)


@pytest.mark.parametrize("matrix", [None, np.eye(3).tolist(), np.diag([1, 1, -1, 1]).tolist(),
                                    np.diag([2, 2, 2, 1]).tolist(), np.eye(4).tolist()])
def test_poses_must_be_rigid_and_away_from_the_origin(matrix):
    with pytest.raises(ValueError):
        map_cameras({"camera_angle_x": .4, "frames": [{"transform_matrix": matrix}]}, 1)
