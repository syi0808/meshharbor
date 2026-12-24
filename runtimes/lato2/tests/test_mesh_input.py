import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import support  # noqa: F401
from lato2 import mesh_input
from lato2.mesh_input import _rasterize, voxels

BOUNDS = [[-0.5] * 3, [0.5] * 3]


class ConditioningView(unittest.TestCase):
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

    def test_view_is_cropped_around_the_surface(self):
        points = np.array([[-0.2, -0.2, 0.05], [0.2, -0.2, 0.05], [0.0, 0.2, 0.05]])
        view = mesh_input.render(points, np.array([[0, 1, 2]]), 128)
        self.assertEqual((view.shape, view.dtype), ((128, 128, 3), np.uint8))
        ys, xs = np.nonzero(view.max(axis=2) > 80)
        # The longer side takes 1 / 1.2 of the picture. Resizing blurs the outline.
        self.assertAlmostEqual(max(np.ptp(xs), np.ptp(ys)) / 128, 1 / 1.2, delta=0.05)

    def test_degenerate_faces_cannot_fill_an_empty_view(self):
        with self.assertRaisesRegex(ValueError, "not visible"):
            mesh_input.render(np.zeros((3, 3)), np.array([[0, 1, 2]]), 128)


class MeshVoxels(unittest.TestCase):
    def test_only_grid_edge_intersections_activate_cells(self):
        # A triangle entirely inside one cell overlaps it, but touches no grid edge.
        points = np.array([[0.30, 0.30, 0.2], [0.30, 0.45, 0.2], [0.45, 0.30, 0.2]]) - 0.5
        self.assertEqual(voxels(points, [[0, 1, 2]], 4, BOUNDS).shape, (0, 3))

    def test_grid_line_ties_activate_four_neighbors_on_each_axis(self):
        # At z=2 only the grid line x=y=2 is included (open start, closed end).
        points = np.array([[-0.25, -0.25, 0], [0.25, -0.25, 0], [-0.25, 0.25, 0]])
        expected = np.array([[1, 1, 2], [1, 2, 2], [2, 1, 2], [2, 2, 2]])
        for axis in range(3):
            cells = voxels(np.roll(points, axis, 1), [[0, 1, 2], [2, 1, 0]], 4, BOUNDS)
            self.assertEqual(cells.dtype, np.int32)
            self.assertEqual(cells.tolist(), sorted(np.roll(expected, axis, 1).tolist()))

    def test_quantized_surface_matches_pinned_voxelizer(self):
        # Sorted coordinates from TRELLIS.2 75fbf018 intersect_qef, before the
        # dual vertex solve. Exercise multiple scanline batches at LATO.2 scale.
        points = np.random.default_rng(42).integers(0, 1024, size=(60, 3)).astype(np.int32)
        faces = np.arange(len(points)).reshape(-1, 3)
        cells = mesh_input.occupied_cells(points, faces, 1024, 64)
        self.assertEqual(len(cells), 18541)
        self.assertEqual(
            hashlib.sha256(cells.astype("<i4").tobytes()).hexdigest(),
            "35946633e546b071eb0330f34fe7b271944e5a85a65cc4b963654537fdf19275",
        )

    def test_work_budget_is_checked_before_expansion(self):
        points = [[-0.5] * 3, [0.5] * 3, [0.0] * 3]
        with self.assertRaisesRegex(ValueError, "traversal budget"):
            voxels(points, [[0, 1, 2]] * 8, 128, BOUNDS)
        with self.assertRaisesRegex(ValueError, "grid size"):
            voxels(points, [[0, 1, 2]], 129, BOUNDS)


class Quantization(unittest.TestCase):
    def test_vertices_in_a_cell_merge_to_their_mean_and_collapsed_faces_go(self):
        points = np.array([[0.0, 0, 0], [0.03, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4]])
        faces = np.array([[0, 2, 3], [1, 3, 4], [0, 1, 2]])
        normalized = mesh_input.normalize(points)
        np.testing.assert_allclose([normalized.min(), normalized.max()], [-0.5, 0.5])
        cells, kept = mesh_input.quantize(normalized, faces, 8)
        self.assertEqual(len(cells), 4)
        corners = [sorted(map(tuple, cells[face].tolist())) for face in kept]
        self.assertEqual(corners, [[(0, 0, 0), (0, 7, 0), (7, 0, 0)], [(0, 0, 0), (0, 0, 7), (0, 7, 0)]])

    def test_a_surface_without_area_is_an_error(self):
        cells = np.array([[0, 0, 0], [5, 5, 5], [10, 10, 10]], dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "no surface left"):
            mesh_input.occupied_cells(cells, np.array([[0, 1, 2]]), 1024, 64)


class ObjInput(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.obj"
            path.write_text(text, encoding="utf-8")
            return mesh_input.read_obj(path)

    def test_reads_what_the_engine_writes(self):
        vertices, faces = self.read("# comment\nv 0 0 0\nv 1 0 0\nv 0 1e-3 0\n\nf 1 2 3\n")
        self.assertEqual(vertices.tolist(), [[0, 0, 0], [1, 0, 0], [0, 0.001, 0]])
        self.assertEqual(faces.tolist(), [[0, 1, 2]])

    def test_rejects_other_content(self):
        triangle = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        for text, message in (("", "empty"), (triangle, "empty"), (triangle + "f 1 2 4\n", "invalid"),
                              (triangle + "f 0 1 2\n", "invalid"), (triangle + "f 1 2 3 1\n", "plain triangles"),
                              ("v nan 0 0\n" + triangle + "f 1 2 3\n", "invalid"),
                              (triangle + "vn 0 0 1\nf 1 2 3\n", "unexpected OBJ record: vn")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                self.read(text)


if __name__ == "__main__":
    unittest.main()
