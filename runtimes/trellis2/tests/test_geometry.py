import importlib.util
import itertools
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trellis2.geometry.nearest import NearestSurface, closest_on_triangles
from trellis2.geometry.remesh import fill_holes, remesh_narrow_band
from trellis2.geometry.voxels import (
    EDGE_VOXELS,
    VoxelIndex,
    dual_grid_mesh,
    neighbor_rows,
    sample_voxels,
)


def sphere(radius=0.3, rings=24, sectors=48):
    """A closed triangle mesh whose faces point outwards."""
    theta = torch.linspace(0, torch.pi, rings + 1)[1:-1]
    phi = torch.arange(sectors) * (2 * torch.pi / sectors)
    theta, phi = torch.meshgrid(theta, phi, indexing="ij")
    ring = torch.stack(
        [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()], dim=-1
    ).reshape(-1, 3)
    vertices = torch.cat([ring, torch.tensor([[0.0, 0, 1], [0, 0, -1]])]) * radius
    top, bottom, faces = len(ring), len(ring) + 1, []
    for i, j in itertools.product(range(rings - 2), range(sectors)):
        a, b = i * sectors + j, i * sectors + (j + 1) % sectors
        faces += [[a, a + sectors, b], [b, a + sectors, b + sectors]]
    last = (rings - 2) * sectors
    for j in range(sectors):
        after = (j + 1) % sectors
        faces += [[top, j, after], [bottom, last + after, last + j]]
    return vertices, torch.tensor(faces, dtype=torch.int32)


def edge_uses(faces):
    """How often each directed edge appears."""
    uses = {}
    for a, b, c in faces.tolist():
        for edge in ((a, b), (b, c), (c, a)):
            uses[edge] = uses.get(edge, 0) + 1
    return uses


def is_closed(faces):
    """Each edge is used equally often in both directions."""
    uses = edge_uses(faces)
    return all(uses.get(edge[::-1]) == count for edge, count in uses.items())


def volume(vertices, faces):
    a, b, c = vertices[faces.long()].double().unbind(dim=1)
    return float((a * torch.linalg.cross(b, c)).sum() / 6)


def random_voxels(count, size):
    coords = torch.unique(torch.randint(0, size, (count, 3), dtype=torch.int32), dim=0)
    return coords[torch.randperm(len(coords))]


class VoxelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_index(self):
        coords = random_voxels(300, 9)
        table = {tuple(voxel): row for row, voxel in enumerate(coords.tolist())}
        asked = torch.tensor(list(itertools.product(range(-1, 11), repeat=3)))
        rows = VoxelIndex(coords, 9).find(asked)
        self.assertEqual(rows.tolist(), [table.get(tuple(voxel), -1) for voxel in asked.tolist()])

    def test_neighbor_rows(self):
        coords = random_voxels(100, 6)
        table = {tuple(voxel): row for row, voxel in enumerate(coords.tolist())}
        expected = [
            [
                table.get(tuple(v + o for v, o in zip(voxel, offset)), len(coords))
                for offset in itertools.product((-1, 0, 1), repeat=3)
            ]
            for voxel in coords.tolist()
        ]
        self.assertEqual(neighbor_rows(coords, 6).tolist(), expected)

    def test_sampling(self):
        size = 5
        coords = random_voxels(60, size)
        values = torch.rand(len(coords), 2)
        table = {tuple(voxel): row for row, voxel in enumerate(coords.tolist())}
        points = torch.rand(200, 3) * (size + 2) - 1
        expected = torch.zeros(len(points), 2)
        for i, point in enumerate(points.tolist()):
            total = 0
            for voxel, row in table.items():
                weight = 1
                for p, v in zip(point, voxel):
                    weight *= max(0, 1 - abs(p - v - 0.5))
                expected[i] += weight * values[row]
                total += weight
            if total:
                expected[i] /= total
        for chunk in (7, 1000):
            actual = sample_voxels(values, coords, size, points, chunk=chunk)
            self.assertTrue(torch.allclose(actual, expected, atol=1e-4))

    def test_dual_grid_mesh(self):
        size = 6
        coords = random_voxels(150, size)
        table = {tuple(voxel): row for row, voxel in enumerate(coords.tolist())}
        dual = torch.rand(len(coords), 3)
        crossed = torch.rand(len(coords), 3) > 0.5
        weights = torch.rand(len(coords), 1)
        expected = []
        for (row, voxel), axis in itertools.product(enumerate(coords.tolist()), range(3)):
            around = [tuple(v + o for v, o in zip(voxel, offset)) for offset in EDGE_VOXELS[axis]]
            if crossed[row, axis] and all(voxel in table for voxel in around):
                q = [table[voxel] for voxel in around]
                if weights[q[0]] * weights[q[2]] > weights[q[1]] * weights[q[3]]:
                    expected += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                else:
                    expected += [[q[0], q[1], q[3]], [q[3], q[1], q[2]]]
        vertices, faces = dual_grid_mesh(coords, dual, crossed, weights, size)
        self.assertGreater(len(expected), 20)
        self.assertEqual(faces.tolist(), expected)
        self.assertTrue(torch.allclose(vertices, (coords + dual) / size - 0.5))


class NearestTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_closest_point_on_one_triangle(self):
        # Compare with a fine grid of points on each triangle.
        steps = 60
        grid = torch.tensor(
            [(i, j) for i in range(steps + 1) for j in range(steps + 1 - i)]
        ) / steps
        corners = torch.rand(200, 3, 3)
        points = torch.rand(200, 3) * 3 - 1
        found = closest_on_triangles(points, corners)
        a, b, c = corners.unbind(dim=1)
        ab, ac = (b - a)[:, None], (c - a)[:, None]
        samples = a[:, None] + grid[None, :, :1] * ab + grid[None, :, 1:] * ac
        sampled = (samples - points[:, None]).norm(dim=2).amin(dim=1)
        distance = (found - points).norm(dim=1)
        self.assertTrue((distance <= sampled + 1e-5).all())
        self.assertTrue((distance >= sampled - 0.03).all())
        # The result is on the triangle.
        gap = (samples - found[:, None]).norm(dim=2).amin(dim=1)
        self.assertLess(float(gap.max()), 0.03)

    def test_matches_every_triangle(self):
        for count in (1, 7, 8, 9, 65, 700):
            vertices = torch.rand(count * 3, 3)
            faces = torch.randint(0, len(vertices), (count, 3))
            points = torch.rand(300, 3) * 2 - 0.5
            corners = vertices[faces]
            pairs = closest_on_triangles(
                points.repeat_interleave(count, dim=0), corners.repeat(len(points), 1, 1)
            ).reshape(len(points), count, 3)
            expected = (pairs - points[:, None]).norm(dim=2).amin(dim=1)
            for budget in (1 << 21, 256):
                distance, closest = NearestSurface(vertices, faces, budget=budget).query(points)
                self.assertTrue(torch.allclose(distance, expected, atol=1e-6))
                self.assertTrue(torch.allclose((closest - points).norm(dim=1), distance))


class RemeshTest(unittest.TestCase):
    def test_fills_small_holes_only(self):
        vertices, faces = sphere()
        self.assertTrue(is_closed(faces))
        whole = volume(vertices, faces)
        self.assertGreater(whole, 0)

        small = torch.ones(len(faces), dtype=torch.bool)
        small[[100, 101, 700]] = False
        filled = fill_holes(vertices, faces[small], 1.0)
        self.assertTrue(is_closed(filled[1]))
        self.assertEqual(len(filled[0]), len(vertices) + 2)
        self.assertAlmostEqual(volume(*filled), whole, delta=1e-3 * whole)

        # Without its top the sphere has one long loop.
        middle = vertices[faces.long()].mean(dim=1)[:, 2]
        cut = faces[middle < 0.1]
        self.assertTrue(torch.equal(fill_holes(vertices, cut, 0.5)[1], cut))
        self.assertTrue(is_closed(fill_holes(vertices, cut, 5.0)[1]))

    def test_holes_that_touch_in_a_vertex(self):
        # Two holes around the vertices of a flat grid, joined in one corner.
        faces, missing = [], {(1, 1), (2, 2)}
        for i, j in itertools.product(range(4), repeat=2):
            if (i, j) not in missing:
                a = i * 5 + j
                faces += [[a, a + 5, a + 6], [a, a + 6, a + 1]]
        line = torch.arange(5.0)
        vertices = torch.cat([torch.cartesian_prod(line, line), torch.zeros(25, 1)], dim=1)
        faces = torch.tensor(faces, dtype=torch.int32)
        filled_vertices, filled = fill_holes(vertices, faces, 4.5)
        self.assertEqual(filled_vertices[25:].tolist(), [[1.5, 1.5, 0], [2.5, 2.5, 0]])
        self.assertEqual(len(filled), len(faces) + 8)
        # The outer border is longer and stays open.
        border = [e for e, _ in edge_uses(filled).items() if e[::-1] not in edge_uses(filled)]
        self.assertEqual(len(border), 16)

    def test_nothing_to_fill(self):
        vertices, faces = sphere()
        self.assertTrue(torch.equal(fill_holes(vertices, faces, 1.0)[1], faces))
        empty = torch.zeros(0, 3, dtype=torch.int32)
        self.assertEqual(len(fill_holes(vertices, empty, 1.0)[1]), 0)

    def test_remesh_wraps_the_surface(self):
        vertices, faces = sphere()
        # An open surface becomes a closed one with some thickness.
        faces = faces[vertices[faces.long()].mean(dim=1)[:, 2] < 0.2]
        resolution, scale = 64, 1.1
        surface = NearestSurface(vertices, faces)
        center = torch.zeros(3)
        wrapped, wrapped_faces = remesh_narrow_band(surface, center, scale, resolution, band=1.0)
        self.assertTrue(is_closed(wrapped_faces))
        self.assertGreater(volume(wrapped, wrapped_faces), 0)
        voxel = scale / resolution
        distance = surface.query(wrapped)[0]
        self.assertLess(float((distance - voxel).abs().max()), voxel)
        self.assertLess(float((distance - voxel).abs().mean()), 0.1 * voxel)

    def test_remesh_needs_a_size_that_halves(self):
        surface = NearestSurface(*sphere())
        with self.assertRaises(ValueError):
            remesh_narrow_band(surface, torch.zeros(3), 1.0, 99)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the packages of the MLX backend")
class OrientTest(unittest.TestCase):
    def test_mixed_faces_become_consistent(self):
        from trellis2.geometry.orient import orient_faces

        torch.manual_seed(0)
        vertices, faces = sphere(rings=8, sectors=12)
        # Two separate spheres and an open cap.
        middle = vertices[faces.long()].mean(dim=1)[:, 2]
        parts = [faces, faces + len(vertices), faces[middle > 0] + 2 * len(vertices)]
        faces = torch.cat(parts)
        vertices = torch.cat([vertices, vertices + 5, vertices - 3])
        mixed = torch.where(torch.rand(len(faces), 1) < 0.5, faces.flip(1), faces)
        self.assertFalse(is_closed(mixed[: len(parts[0])]))
        result = torch.from_numpy(orient_faces(vertices.numpy(), mixed.numpy()))
        a, b, c = vertices[faces.long()].unbind(dim=1)
        expected = torch.linalg.cross(b - a, c - a)
        a, b, c = vertices[result.long()].unbind(dim=1)
        self.assertTrue(torch.allclose(torch.linalg.cross(b - a, c - a), expected, atol=1e-6))

    def check_sphere(self, vertices, faces, others):
        """The faces of the sphere all face outwards, whatever is attached to them."""
        from trellis2.geometry.orient import orient_faces

        generator = torch.Generator().manual_seed(0)
        everything = torch.cat([faces, torch.tensor(others, dtype=torch.int32)])
        mixed = torch.where(torch.rand(len(everything), 1, generator=generator) < 0.5, everything.flip(1), everything)
        result = torch.from_numpy(orient_faces(vertices.numpy(), mixed.numpy()))[: len(faces)]
        a, b, c = vertices[result.long()].unbind(dim=1)
        outward = (torch.linalg.cross(b - a, c - a) * (a + b + c)).sum(dim=1) > 0
        self.assertEqual(int(outward.sum()), len(faces))

    def test_a_surface_without_a_consistent_winding(self):
        vertices, faces = sphere(rings=8, sectors=12)
        # A tube joins two holes the wrong way around, as in a Klein bottle.
        first, second = faces[0].tolist(), faces[70].tolist()
        kept = torch.cat([faces[1:70], faces[71:]])
        tube = []
        for i in range(3):
            a, b, c, d = first[i], first[(i + 1) % 3], second[i], second[(i + 1) % 3]
            tube += [[a, b, c], [b, d, c]]
        self.assertFalse(is_closed(torch.cat([kept, torch.tensor(tube, dtype=torch.int32)])))
        self.check_sphere(vertices, kept, tube)

    def test_a_wall_inside_does_not_split_the_surface(self):
        vertices, faces = sphere(rings=8, sectors=12)
        # The wall ends at the equator, whose edges then have three faces.
        ring = [3 * 12 + i for i in range(12)]
        self.check_sphere(vertices, faces, [[ring[0], ring[i], ring[i + 1]] for i in range(1, 11)])


if __name__ == "__main__":
    unittest.main()
