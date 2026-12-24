"""Validated Blender/NeRF cameras, one for each input image."""

from dataclasses import dataclass
import math

import numpy as np

ORBIT_FIELDS = ("azimuth_degrees", "elevation_degrees", "distance")


@dataclass(frozen=True)
class CameraRig:
    camera_angle_x: np.ndarray
    distance: np.ndarray
    transform_matrix: np.ndarray
    mesh_scale: float


def is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def orbit_camera_pose(azimuth_degrees, elevation_degrees, distance):
    """Build a Z-up c2w camera looking at the origin, with zero roll."""
    if not all(is_finite_number(value) for value in (azimuth_degrees, elevation_degrees, distance)):
        raise ValueError("Orbit angles and distance must be finite JSON numbers")
    if not -90 <= elevation_degrees <= 90 or distance <= 0:
        raise ValueError("Elevation must be between -90 and 90 degrees; distance must be positive")
    azimuth = math.radians(azimuth_degrees % 360)
    elevation = math.radians(elevation_degrees)
    sin_azimuth, cos_azimuth = math.sin(azimuth), math.cos(azimuth)
    sin_elevation, cos_elevation = math.sin(elevation), math.cos(elevation)
    return [
        [cos_azimuth, -sin_elevation * sin_azimuth, cos_elevation * sin_azimuth,
         distance * cos_elevation * sin_azimuth],
        [sin_azimuth, sin_elevation * cos_azimuth, -cos_elevation * cos_azimuth,
         -distance * cos_elevation * cos_azimuth],
        [0, cos_elevation, sin_elevation, distance * sin_elevation],
        [0, 0, 0, 1],
    ]


def map_cameras(metadata, view_count):
    """Return the rig in image order: frame i of the result belongs to image i."""
    if not isinstance(metadata, dict) or not isinstance(metadata.get("frames"), list) or not metadata["frames"]:
        raise ValueError("Camera metadata must contain a nonempty frames list")
    frames = metadata["frames"]
    if len(frames) != view_count:
        raise ValueError("Provide exactly one camera frame for each image")
    if any(not isinstance(frame, dict) for frame in frames):
        raise ValueError("Each frame must be an object")
    indexed = ["image_index" in frame for frame in frames]
    if any(indexed) and not all(indexed):
        raise ValueError("Use image_index on every frame, or image order for every frame")
    ordered = [None] * view_count
    for position, frame in enumerate(frames):
        index = frame.get("image_index", position)
        if type(index) is not int or not 0 <= index < view_count or ordered[index] is not None:
            raise ValueError("image_index must map each image exactly once")
        ordered[index] = frame_camera(frame, metadata.get("camera_angle_x"))
    angles, poses = zip(*ordered)
    return camera_rig(angles, poses, metadata.get("mesh_scale", 1.0))


def frame_camera(frame, shared_angle):
    """Return the horizontal field of view in radians and the 4x4 c2w pose of one frame."""
    if "transform_matrix" in frame:
        if any(name in frame for name in ORBIT_FIELDS):
            raise ValueError("Choose a camera matrix or orbit parameters, not both")
        pose = frame["transform_matrix"]
    else:
        if any(name not in frame for name in (*ORBIT_FIELDS, "fov_degrees")):
            raise ValueError("Each image needs a camera matrix or azimuth/elevation/distance/FOV")
        pose = orbit_camera_pose(*(frame[name] for name in ORBIT_FIELDS))
    if "fov_degrees" not in frame:
        return frame.get("camera_angle_x", shared_angle), pose
    fov = frame["fov_degrees"]
    if not is_finite_number(fov) or not 0 < fov < 180 or "camera_angle_x" in frame:
        raise ValueError("Use one finite FOV in degrees (0-180) or camera_angle_x in radians")
    return math.radians(fov), pose


def camera_rig(angles, poses, mesh_scale):
    if not is_finite_number(mesh_scale) or mesh_scale <= 0:
        raise ValueError("mesh_scale must be finite and positive")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        inverse_scale = np.float32(1.0) / np.float32(mesh_scale)
    if not np.isfinite(inverse_scale) or inverse_scale <= 0:
        raise ValueError("mesh_scale must have a finite positive float32 reciprocal")
    cameras = []
    for angle, pose in zip(angles, poses):
        if not is_finite_number(angle) or not 0 < angle < math.pi:
            raise ValueError("Each view needs camera_angle_x in radians between 0 and pi")
        camera = np.asarray(pose, dtype=np.float32)
        if camera.shape != (4, 4) or not np.isfinite(camera).all():
            raise ValueError("Each transform_matrix must be a finite 4x4 c2w matrix")
        if (not np.allclose(camera[3], [0, 0, 0, 1], atol=1e-5)
                or not np.allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(camera[:3, :3]), 1.0, atol=1e-4)):
            raise ValueError("Each transform_matrix must be a rigid, right-handed c2w pose")
        if np.linalg.norm(camera[:3, 3].astype(np.float64)) <= 0:
            raise ValueError("Camera distance must be positive")
        cameras.append(camera)
    cameras = np.stack(cameras)[None]
    distances = np.linalg.norm(cameras[..., :3, 3].astype(np.float64), axis=-1).astype(np.float32)
    if not np.isfinite(distances).all():
        raise ValueError("Camera distances must be finite")
    angles = np.array([angles], dtype=np.float32)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        focal_pixels = (np.float32(16) / np.tan(angles / np.float32(2))) * np.float32(1024) / np.float32(32)
    if not np.isfinite(focal_pixels).all() or np.any(focal_pixels <= 0):
        raise ValueError("Camera FOV must produce finite positive float32 focal lengths")
    return CameraRig(angles, distances, cameras, float(mesh_scale))
