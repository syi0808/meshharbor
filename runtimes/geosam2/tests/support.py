"""A model and its views without Blender, and a network without weights."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geosam2 import views as view_files  # noqa: E402
from geosam2.glb import pack_glb  # noqa: E402

SIZE = 64
# The views show the model moved and then scaled by this much.
TRANSLATION, SCALE = np.array((0.5, 0, 0)), 0.5
CORNERS = [(x, y, 0) for y in (-0.5, 0.5) for x in (-0.5, 0, 0.5)]
# Two triangles left of the middle, two right of it, and one behind all of them.
POSITIONS = np.array([*CORNERS, (-0.1, -0.1, -0.5), (0.1, -0.1, -0.5), (0, 0.1, -0.5)])
TRIANGLES = np.array([(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (6, 7, 8)])


def write_model(path):
    x, y, z = POSITIONS.T
    placed = np.stack((x, z, -y), axis=1) / SCALE - TRANSLATION
    positions, indices = placed.astype("<f4").tobytes(), TRIANGLES.astype("<u4").tobytes()
    path.write_bytes(pack_glb({
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(positions + indices)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(POSITIONS), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": TRIANGLES.size, "type": "SCALAR"},
        ],
    }, positions + indices))


def write_views(directory):
    """Every camera is right in front of the square, which fills the middle of the picture."""
    import OpenEXR
    from PIL import Image

    directory.mkdir()
    write_model(directory / "mesh.glb")
    camera = np.eye(4)
    camera[2, 3] = 2
    (directory / "meta.json").write_text(json.dumps({
        "camera_angle_x": 2 * np.arctan(0.5), "transforms": [camera.tolist()] * view_files.COUNT,
        "scaling_factor": SCALE, "translation": TRANSLATION.tolist(),
    }))
    surface = np.zeros((SIZE, SIZE), dtype=bool)
    surface[SIZE // 4:-SIZE // 4, SIZE // 4:-SIZE // 4] = True
    picture = np.full((SIZE, SIZE, 4), 128, dtype=np.uint8)
    picture[..., 3] = 255 * surface
    depth = np.where(surface, 2, 1e10).astype(np.float32)
    for index in range(view_files.COUNT):
        for kind in ("color", "normal"):
            Image.fromarray(picture).save(directory / f"{kind}_{index:04d}.webp", lossless=True)
        OpenEXR.File({"type": OpenEXR.scanlineimage}, {"V": depth}).write(str(directory / f"depth_{index:04d}.exr"))
    return directory


class RightHalf:
    """Finds the right half of the square wherever someone clicks."""

    def __init__(self):
        self.encoded = 0

    def encode(self, normals, positions):
        self.encoded += 1
        return positions

    def click(self, features, points, labels):
        return np.where(features[..., 0] > 0, 9.0, -9.0), "memory", "pointer"

    def track(self, features, memories, pointers, span):
        return self.click(features, None, None)

    def show(self, features, mask):
        return self.click(features, None, None)
