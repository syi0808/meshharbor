"""Posed images that keep their calibration, framing and alpha."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import warnings

import numpy as np
from PIL import Image
import torch

from .cameras import CameraRig, map_cameras
from .weights import sha256_file


def front_camera(distance):
    return np.array([[1, 0, 0, 0], [0, 0, -1, -distance], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)


def relative_cameras(rig):
    """Move the rig so that the first view is the front camera."""
    cameras = rig.transform_matrix[0]
    return front_camera(rig.distance[0, 0])[None] @ (np.linalg.inv(cameras[:1]) @ cameras)


@dataclass(frozen=True)
class PosedViews:
    images: tuple[Image.Image, ...]
    fingerprints: tuple[str, ...]
    rig: CameraRig
    transforms: np.ndarray
    identity: dict

    def camera(self, index):
        return {"camera_angle_x": float(self.rig.camera_angle_x[0, index]),
                "distance": float(self.rig.distance[0, index]), "mesh_scale": self.rig.mesh_scale,
                "transform_matrix": self.transforms[index]}

    def tensor(self, index, size, device):
        resized = self.images[index].resize((size, size), Image.Resampling.LANCZOS)
        array = np.asarray(resized, dtype=np.float32) / 255
        array = array[..., :3] * array[..., 3:4]
        return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(device)


def read_views(paths, metadata):
    """Read one image per camera. Paths inside the camera JSON are ignored."""
    paths = tuple(Path(path) for path in paths)
    rig = map_cameras(metadata, len(paths))
    if not np.allclose(rig.transform_matrix[0, 0], front_camera(rig.distance[0, 0]), atol=1e-4, rtol=0):
        warnings.warn("View zero is not canonical front; the output uses its frame.", UserWarning, stacklevel=2)
    images, fingerprints, records = [], [], []
    for index, path in enumerate(paths):
        with Image.open(path) as source:
            image = source.convert("RGBA")
        if not np.any(np.asarray(image.getchannel("A")) > 127):
            raise ValueError(f"View has no foreground pixels: {path.name}")
        images.append(image)
        fingerprints.append(hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest())
        records.append({"image_index": index, "sha256": sha256_file(path),
                        "camera_angle_x": float(rig.camera_angle_x[0, index]),
                        "transform_matrix": rig.transform_matrix[0, index].tolist()})
    return PosedViews(tuple(images), tuple(fingerprints), rig, relative_cameras(rig),
                      {"frames": records, "mesh_scale": rig.mesh_scale})


def encode_views(model, views, size, device):
    cache, encoded = {}, []
    for index, fingerprint in enumerate(views.fingerprints):
        if fingerprint not in cache:
            cache[fingerprint] = model(views.tensor(index, size, device)).cpu()
        encoded.append(cache[fingerprint])
    return tuple(encoded)
