"""Export a sphere whose material is known at every point."""

import importlib.util
import itertools
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import trimesh

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import fake_cumesh
from test_geometry import sphere
from trellis2.export import _drop_specks, export_on_cpu, export_on_cuda
from trellis2.pipeline import VoxelMesh

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
RESOLUTION = 64
RADIUS = 0.3


def material(points):
    """Six smooth channels that differ in every direction."""
    x, y, z = (points / RADIUS).unbind(dim=1)
    return torch.stack([x, y, z, x * y, y * z, z * x], dim=1) * 0.3 + 0.5


def voxel_sphere():
    vertices, faces = sphere(RADIUS)
    line = torch.arange(RESOLUTION)
    coords = torch.cartesian_prod(line, line, line).int()
    centers = (coords + 0.5) / RESOLUTION - 0.5
    near = (centers.norm(dim=1) - RADIUS).abs() < 2 / RESOLUTION
    return VoxelMesh(vertices, faces, coords[near], material(centers[near]), RESOLUTION)


class ExportTest(unittest.TestCase):
    def check(self, scene, offset, size):
        """Look up the texture in the middle of every face."""
        corners = torch.tensor(np.asarray(scene.vertices)[scene.faces], dtype=torch.float32)
        middles = corners.mean(dim=1)
        # Undo the change from z up to y up.
        middles = torch.stack([middles[:, 0], -middles[:, 2], middles[:, 1]], dim=1)
        self.assertLess(float((middles.norm(dim=1) - RADIUS).abs().max()), offset + 0.02)
        uvs = scene.visual.uv[scene.faces].mean(axis=1)
        columns = np.clip((uvs[:, 0] * size).astype(int), 0, size - 1)
        # glTF counts rows from the top. trimesh flips v when it writes the file.
        rows = np.clip(((1 - uvs[:, 1]) * size).astype(int), 0, size - 1)
        image = scene.visual.material
        color = np.asarray(image.baseColorTexture)[rows, columns] / 255
        surface = np.asarray(image.metallicRoughnessTexture)[rows, columns] / 255
        found = np.column_stack([color[:, :3], surface[:, 2], surface[:, 1], color[:, 3]])
        expected = material(middles / middles.norm(dim=1, keepdim=True) * RADIUS).numpy()
        difference = np.abs(found - expected)
        self.assertLess(float(np.quantile(difference, 0.99)), 0.06)
        self.assertLess(float(difference.mean()), 0.02)
        self.assertTrue((surface[:, 0] == 0).all())
        # Normals are turned together with the vertices.
        direction = np.asarray(scene.vertices)
        direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        return (direction * scene.vertex_normals).sum(axis=1)

    @unittest.skipUnless(HAS_SCIPY, "needs the packages of the MLX backend")
    def test_on_the_cpu(self):
        for target in (1000, 10**6):
            scene = export_on_cpu(voxel_sphere(), target, 512, "cpu")
            self.assertLess(abs(len(scene.faces) - min(target, 2208)), 60)
            along = self.check(scene, 0, 512)
            self.assertGreater(float(along.min()), 0.9)
            self.assertTrue(scene.visual.material.doubleSided)

    @unittest.skipUnless(HAS_SCIPY and torch.backends.mps.is_available(), "needs Metal")
    def test_baking_on_metal(self):
        self.check(export_on_cpu(voxel_sphere(), 1000, 512, "mps"), 0, 512)

    def test_the_cuda_path(self):
        with patch.dict(sys.modules, cumesh=fake_cumesh):
            scene = export_on_cuda(voxel_sphere(), 4000, 512)
        self.assertLess(len(scene.faces), 4100)
        along = self.check(scene, 1.1 / RESOLUTION, 512)
        # The surface is wrapped from both sides.
        self.assertGreater(int((along > 0.8).sum()), 500)
        self.assertGreater(int((along < -0.8).sum()), 500)
        self.assertFalse(scene.visual.material.doubleSided)

    @unittest.skipUnless(HAS_SCIPY, "needs the packages of the MLX backend")
    def test_only_loose_parts_are_specks(self):
        vertices, faces = (array.numpy() for array in sphere(rings=8, sectors=12))
        # A wall inside cuts off a cap of 12 faces, and a small tetrahedron floats next to it.
        wall = [[0, i, i + 1] for i in range(1, 11)]
        corners = np.array([[1, 0, 0], [1.1, 0, 0], [1, 0.1, 0], [1, 0, 0.1]])
        speck = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]) + len(vertices)
        mesh = trimesh.Trimesh(
            np.concatenate([vertices, corners]), np.concatenate([faces, wall, speck]), process=False
        )
        _drop_specks(mesh)
        self.assertEqual((len(mesh.vertices), len(mesh.faces)), (len(vertices), len(faces) + len(wall)))

    @unittest.skipUnless(HAS_SCIPY, "needs the packages of the MLX backend")
    def test_too_few_faces(self):
        with self.assertRaisesRegex(ValueError, "faces"):
            export_on_cpu(voxel_sphere(), 1, 64, "cpu")


if __name__ == "__main__":
    unittest.main()
