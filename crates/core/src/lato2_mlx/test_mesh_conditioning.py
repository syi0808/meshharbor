import hashlib
import unittest

import numpy as np
import torch

from mesh_conditioning import mesh_voxels


BOUNDS = [[-0.5] * 3, [0.5] * 3]


class MeshVoxels(unittest.TestCase):
    def test_only_grid_edge_intersections_activate_cells(self):
        # A triangle entirely inside one cell overlaps it, but touches no grid edge.
        points = np.array([[0.30, 0.30, 0.2], [0.30, 0.45, 0.2], [0.45, 0.30, 0.2]]) - 0.5
        coords, _, _ = mesh_voxels(points, [[0, 1, 2]], 4, BOUNDS)
        self.assertEqual(tuple(coords.shape), (0, 3))

    def test_grid_line_ties_activate_four_neighbors_on_each_axis(self):
        # At z=2 only the grid line x=y=2 is included (open start, closed end).
        points = np.array([[-0.25, -0.25, 0], [0.25, -0.25, 0], [-0.25, 0.25, 0]])
        expected = np.array([[1, 1, 2], [1, 2, 2], [2, 1, 2], [2, 2, 2]])
        for axis in range(3):
            coords, _, _ = mesh_voxels(np.roll(points, axis, 1), [[0, 1, 2], [2, 1, 0]], 4, BOUNDS)
            self.assertEqual(coords.dtype, torch.int32)
            self.assertEqual(coords.tolist(), sorted(np.roll(expected, axis, 1).tolist()))

    def test_quantized_surface_matches_pinned_voxelizer(self):
        # Sorted coordinates from TRELLIS.2 75fbf018 intersect_qef, before the
        # dual vertex solve. Exercise multiple scanline batches at LATO.2 scale.
        points = np.random.default_rng(42).integers(0, 1024, size=(60, 3))
        points = (points / 1023 - 0.5).clip(-0.5 + 1e-6, 0.5 - 1e-6).astype(np.float32)
        faces = np.arange(len(points)).reshape(-1, 3)
        coords, _, _ = mesh_voxels(torch.from_numpy(points * 0.99999), torch.from_numpy(faces), 64, BOUNDS)
        self.assertEqual(len(coords), 18541)
        self.assertEqual(
            hashlib.sha256(coords.numpy().astype("<i4").tobytes()).hexdigest(),
            "35946633e546b071eb0330f34fe7b271944e5a85a65cc4b963654537fdf19275",
        )

    def test_work_budget_is_checked_before_expansion(self):
        points = [[-0.5] * 3, [0.5] * 3, [0.0] * 3]
        with self.assertRaisesRegex(ValueError, "traversal budget"):
            mesh_voxels(points, [[0, 1, 2]] * 8, 128, BOUNDS)
        with self.assertRaisesRegex(ValueError, "grid size"):
            mesh_voxels(points, [[0, 1, 2]], 129, BOUNDS)


if __name__ == "__main__":
    unittest.main()
