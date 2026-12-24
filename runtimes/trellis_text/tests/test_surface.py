import unittest

import numpy as np

import support  # noqa: F401  Puts the runtime on the import path.
from trellis_text import surface
from trellis_text.flexicubes_tables import check_table, dmc_table


class SurfaceTests(unittest.TestCase):
    def test_isolated_negative_corner_builds_a_closed_outward_mesh(self):
        duals = np.full((256, 4, 7), -1, dtype=np.int32)
        checks = np.zeros((256, 5), dtype=np.int32)
        for corner in range(8):
            incident = np.flatnonzero((surface.EDGES == corner).any(axis=1))
            duals[1 << corner, 0, :3] = incident
        cells = np.array([[1, 1, 1]], dtype=np.int32)
        features = np.zeros((1, 53), dtype=np.float32)
        features[:, :8] = 1
        features[:, 0] = -0.5
        verts, faces = surface.extract_surface(cells, features, 4, (duals, checks))
        self.assertEqual((verts.shape, faces.shape), ((8, 3), (12, 3)))
        triangles = verts[faces]
        signed_volume = np.sum(triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2])) / 6
        self.assertGreater(signed_volume, 0)
        edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue((counts == 2).all())

        features[:, 8:11] = 0.5
        features[:, 32:44] = np.linspace(-1, 1, 12)
        changed, _ = surface.extract_surface(cells, features, 4, (duals, checks))
        self.assertFalse(np.allclose(verts, changed))

    def test_compact_corners_match_dense_averages_and_case_order_at_grid_edges(self):
        rng = np.random.default_rng(42)
        resolution = 8
        corners = surface.CORNERS
        cells = np.indices((resolution,) * 3).reshape(3, -1).T
        for fraction in (0.02, 0.35, 1.0):
            coords = cells[rng.random(len(cells)) < fraction]
            coords = np.unique(np.vstack([coords, corners * (resolution - 1)]), axis=0)
            rng.shuffle(coords)
            features = rng.standard_normal((len(coords), 53)).astype(np.float32)
            features[:8, :8] = -1
            attrs, index, cases = surface.grid_attributes(coords, features, resolution)
            expected = np.zeros((resolution + 1,) * 3 + (4,), dtype=np.float32)
            counts = np.zeros(expected.shape[:-1], dtype=np.uint8)
            for i, corner in enumerate(corners):
                sites = tuple((coords + corner).T)
                counts[sites] += 1
                expected[sites + (0,)] += features[:, i] - 1.0 / resolution
                expected[sites + (slice(1, 4),)] += features[:, 8 + 3 * i:11 + 3 * i]
            expected /= np.maximum(counts, 1)[..., None]
            expected[..., 0][counts == 0] = 1
            self.assertEqual(len(attrs), 1 + np.count_nonzero(counts))
            self.assertEqual(attrs[index].tobytes(), expected.tobytes())
            dense = np.zeros((resolution,) * 3, dtype=np.uint8)
            for i, corner in enumerate(corners):
                block = tuple(slice(x, x + resolution) for x in corner)
                dense |= (expected[..., 0][block] < 0).astype(np.uint8) << i
            np.testing.assert_array_equal(cases, dense)
            active = np.argwhere((dense != 0) & (dense != 255))
            mixed, ids = surface.surface_cases(cases, np.zeros((256, 5), dtype=np.int32))
            np.testing.assert_array_equal(mixed, active)
            np.testing.assert_array_equal(ids, dense[tuple(active.T)])

    def test_case_inversion_checks_only_neighbors_in_the_original_domain(self):
        grid = np.zeros((3, 3, 3), dtype=np.uint8)
        grid[:, 0, 1] = [5, 9, 5]
        checks = np.zeros((256, 5), dtype=np.int32)
        checks[5] = [1, 1, 0, 0, 250]
        checks[9] = [1, -1, 0, 0, 246]
        _, ids = surface.surface_cases(grid, checks)
        np.testing.assert_array_equal(ids, [250, 246, 5])

    def test_outside_cells_are_rejected_before_flattening(self):
        for x in (-1, 8):
            with self.assertRaisesRegex(ValueError, "outside"):
                surface.grid_attributes(np.array([[x, 0, 0]]), np.zeros((1, 53)), 8)

    def test_lookup_tables_have_the_expected_shape(self):
        self.assertEqual(np.array(dmc_table).shape, (256, 4, 7))
        self.assertEqual(np.array(check_table).shape, (256, 5))

    def test_sphere_is_closed_with_the_real_tables(self):
        resolution = 16
        coords = np.indices((resolution,) * 3).reshape(3, -1).T.astype(np.int32)
        features = np.zeros((len(coords), 53), dtype=np.float32)
        corners = (coords[:, None] + surface.CORNERS) / resolution - 0.5
        # The extraction adds a bias of one cell to the distances.
        features[:, :8] = np.linalg.norm(corners, axis=-1) - 0.3 + 1 / resolution
        vertices, faces = surface.extract_surface(coords, features, resolution, (dmc_table, check_table))
        edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        self.assertTrue((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())
        self.assertLess(np.abs(np.linalg.norm(vertices, axis=1) - 0.3).max(), 0.5 / resolution)
        triangles = vertices[faces]
        volume = np.sum(triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2])) / 6
        self.assertAlmostEqual(volume, 4 / 3 * np.pi * 0.3 ** 3, delta=0.01)


if __name__ == "__main__":
    unittest.main()
