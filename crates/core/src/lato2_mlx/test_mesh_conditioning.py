import hashlib
import unittest

import numpy as np
import torch

from mesh_conditioning import WhiteModelRenderer, _rasterize, mesh_voxels


BOUNDS = [[-0.5] * 3, [0.5] * 3]


class ConditioningRenderer(unittest.TestCase):
    def test_clipped_edges_and_depth_ties_in_one_batch(self):
        screen = np.array([[-0.5, 0.5], [2.5, 0.5], [-0.5, 3.5]])
        faces = np.array([[0, 1, 2], [0, 2, 1]])
        colors = np.array([[1, 2, 3], [4, 5, 6]])
        pixels, depth = _rasterize(screen, np.ones(3), faces, colors, 3)
        expected = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(depth, expected)
        np.testing.assert_array_equal(pixels, expected[:, :, None] * colors[0])

    def test_overlapping_triangles_keep_nearest_pixel_and_first_depth_tie(self):
        # The first triangle alone spans multiple 65,536-sample batches.
        corners = [[0, 0], [320, 0], [0, 320]]
        screen = np.array(corners * 3 + [[0, 0]] * 3, dtype=np.float64)
        inverse_z = np.array([1, 1, 1, 0.5, 1.5, 0.5, 0.5, 1.5, 0.5, 3, 3, 3])
        faces = np.arange(12).reshape(-1, 3)
        colors = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]])
        pixels, depth = _rasterize(screen, inverse_z, faces, colors, 320)
        y, x = np.mgrid[:320, :320] + 0.5
        # The sloping surface is closer only on the right half.
        inside = x + y < 320
        np.testing.assert_array_equal(pixels[inside], colors[(x[inside] > 160).astype(int)])
        np.testing.assert_allclose(depth[inside], np.maximum(1, 0.5 + x[inside] / 320))
        self.assertFalse(pixels[x + y > 320].any())
        self.assertFalse(depth[x + y > 320].any())

    def test_degenerate_faces_cannot_fill_an_empty_view(self):
        renderer = WhiteModelRenderer(128, 1.2)
        with self.assertRaisesRegex(ValueError, "empty view"):
            renderer.render(np.zeros((3, 3)), np.array([[0, 1, 2]]), 1, [45], [30])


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
