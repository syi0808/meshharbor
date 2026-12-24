"""Read the pictures that `render_views.py` draws of a model from 12 sides."""

import json
import math
from pathlib import Path

import numpy as np

COUNT = 12
IMAGE_SIZE = 1024
# The renderer writes a larger depth where there is no surface.
FARTHEST = 65500
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
SPREAD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


class View:
    """One side of the model: how far away its surface is, and where the camera was."""

    def __init__(self, depth, covered, camera, tangent):
        self.depth = depth
        self.covered = covered
        self.camera = camera
        # Of half the angle of view, which is the same in both directions.
        self.tangent = tangent

    def positions(self):
        """(height, width, 3): where the surface in every pixel is, 0 where there is none."""
        side = len(self.depth)
        line = (np.arange(side, dtype=np.float32) + 0.5 - side // 2) / (0.5 * side / self.tangent)
        surface = self.depth < FARTHEST
        rays = np.stack((*np.meshgrid(line, -line), np.full((side, side), -1.0)), axis=2)[surface]
        points = rays * self.depth[surface, None] @ self.camera[:3, :3].T + self.camera[:3, 3]
        positions = np.zeros((side, side, 3), dtype=np.float32)
        positions[surface] = points.clip(-1, 1)
        return positions

    def project(self, points):
        """The place of every point in the picture, from 0 to 1 like (x, y), and its depth."""
        to_camera = np.linalg.inv(self.camera).astype(np.float32)
        x, y, z = (points @ to_camera[:3, :3].T + to_camera[:3, 3]).T
        scale = 1 / (-z * np.float32(self.tangent))
        return (x * scale + 1) / 2, (1 - y * scale) / 2, -z


class Views:
    """The pictures of one model."""

    def __init__(self, root):
        self.root = Path(root)
        metadata = json.loads((self.root / "meta.json").read_text())
        self.cameras = np.asarray(metadata["transforms"], dtype=np.float64)
        self.translation = np.asarray(metadata["translation"], dtype=np.float64)
        self.scale = float(metadata["scaling_factor"])
        angle = float(metadata["camera_angle_x"])
        if (self.cameras.shape != (COUNT, 4, 4) or self.translation.shape != (3,) or not 0 < angle < math.pi
                or not np.isfinite(self.cameras).all() or not np.isfinite(self.translation).all()
                or not 0 < self.scale < math.inf):
            raise ValueError("The camera metadata does not describe 12 views.")
        self.tangent = math.tan(angle / 2)

    def read(self, index):
        """The normals that the network looks at, and the view."""
        normals = self._picture("normal", index)
        # Normals are drawn on white, like in training.
        opacity = normals[..., 3:] / np.float32(255)
        colors = normals[..., :3] / np.float32(255) * opacity + 1 - opacity
        covered = self._picture("color", index)[..., 3] > 0
        return (colors - MEAN) / SPREAD, View(self._depth(index), covered, self.cameras[index], self.tangent)

    def _picture(self, kind, index):
        from PIL import Image

        path = self.root / f"{kind}_{index:04d}.webp"
        with Image.open(path) as picture:
            if picture.size != (IMAGE_SIZE, IMAGE_SIZE) or picture.mode != "RGBA":
                raise ValueError(f"{path.name} is not a {IMAGE_SIZE} pixel RGBA picture.")
            return np.asarray(picture)

    def _depth(self, index):
        import OpenEXR

        path = self.root / f"depth_{index:04d}.exr"
        with OpenEXR.File(str(path), separate_channels=True) as picture:
            channels = picture.channels()
            depth = (channels["B"] if "B" in channels else next(iter(channels.values()))).pixels
        if depth.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"{path.name} is not a {IMAGE_SIZE} pixel picture.")
        return depth.astype(np.float32)

    def place(self, points):
        """Move points of the model to where they were when the pictures were drawn."""
        x, y, z = np.moveaxis(points.astype(np.float64), -1, 0)
        return (np.stack((x, -z, y), axis=-1) + self.translation) * self.scale
