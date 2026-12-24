import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trellis2.geometry.raster import SUBTEXELS, rasterize_uv


def reference(uvs, faces, size):
    """One texel and one face at a time, with exact Python integers."""
    corners = torch.round(uvs * (size * SUBTEXELS)).long().tolist()
    half = SUBTEXELS // 2
    covered = np.full((size, size), -1)
    for row in range(size):
        for column in range(size):
            x, y = column * SUBTEXELS + half, row * SUBTEXELS + half
            for index, face in enumerate(faces.tolist()):
                a, b, c = (corners[i] for i in face)
                area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if area == 0:
                    continue
                if area < 0:
                    b, c = c, b
                inside = True
                for p, q in ((a, b), (b, c), (c, a)):
                    dx, dy = q[0] - p[0], q[1] - p[1]
                    edge = dx * (y - p[1]) - dy * (x - p[0])
                    owned = dy > 0 or (dy == 0 and dx < 0)
                    inside &= edge > 0 or (edge == 0 and owned)
                if inside:
                    covered[row, column] = index
    return covered


def grid_mesh(cells):
    """A square of two triangles per cell that fills the UV space."""
    line = torch.linspace(0, 1, cells + 1)
    v, u = torch.meshgrid(line, line, indexing="ij")
    uvs = torch.stack([u, v], dim=-1).reshape(-1, 2)
    corner = (torch.arange(cells)[:, None] * (cells + 1) + torch.arange(cells)).reshape(-1)
    first = torch.stack([corner, corner + 1, corner + cells + 2], dim=1)
    second = torch.stack([corner, corner + cells + 2, corner + cells + 1], dim=1)
    return uvs, torch.stack([first, second], dim=1).reshape(-1, 3)


class RasterTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_matches_the_reference(self):
        for size in (1, 7, 24):
            # Rounded coordinates put many texel centers exactly on edges and corners.
            for step in (None, size * 2):
                uvs = torch.rand(40, 2) * 1.4 - 0.2
                if step:
                    uvs = torch.round(uvs * step) / step
                faces = torch.randint(0, 40, (30, 3))
                covered, _ = rasterize_uv(uvs, faces, size)
                np.testing.assert_array_equal(covered.numpy(), reference(uvs, faces, size))

    def test_small_chunks_change_nothing(self):
        uvs, faces = torch.rand(300, 2), torch.randint(0, 300, (200, 3))
        expected = rasterize_uv(uvs, faces, 64)
        for budget in (1, 50, 1000):
            actual = rasterize_uv(uvs, faces, 64, budget=budget)
            self.assertTrue(torch.equal(actual[0], expected[0]))
            self.assertTrue(torch.equal(actual[1], expected[1]))

    def test_shared_edges_belong_to_one_face(self):
        # 32 cells on 64 texels: every diagonal passes through texel centers.
        uvs, faces = grid_mesh(32)
        covered, _ = rasterize_uv(uvs, faces, 64)
        self.assertTrue((covered >= 0).all())
        counts = torch.zeros(64, 64, dtype=torch.int64)
        for part in torch.split(torch.arange(len(faces)), 1):
            counts += rasterize_uv(uvs, faces[part], 64)[0] >= 0
            if part.item() >= 255:
                break
        self.assertEqual(int(counts.max()), 1)

    def test_weights_rebuild_the_texel_center(self):
        uvs, faces = torch.rand(60, 2), torch.randint(0, 60, (40, 3))
        size = 128
        covered, weights = rasterize_uv(uvs, faces, size)
        rows, columns = torch.nonzero(covered >= 0, as_tuple=True)
        weights = weights[rows, columns]
        self.assertGreater(len(rows), 1000)
        self.assertGreaterEqual(float(weights.min()), 0)
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(len(rows)), atol=1e-5))
        corners = uvs[faces[covered[rows, columns].long()]]
        found = (corners * weights.unsqueeze(2)).sum(dim=1)
        centers = torch.stack([columns + 0.5, rows + 0.5], dim=1) / size
        # Corners were rounded by at most half a subtexel along each axis.
        self.assertLess(float((found - centers).abs().max()), 0.51 / (size * SUBTEXELS) + 1e-6)

    def test_nothing_to_draw(self):
        covered, weights = rasterize_uv(torch.zeros(3, 2), torch.tensor([[0, 1, 2]]), 8)
        self.assertTrue((covered == -1).all())
        self.assertTrue((weights == 0).all())
        covered, _ = rasterize_uv(torch.zeros(0, 2), torch.zeros(0, 3, dtype=torch.long), 8)
        self.assertTrue((covered == -1).all())


if __name__ == "__main__":
    unittest.main()
