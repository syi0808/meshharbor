import itertools
import unittest
import unittest.mock
from collections import Counter

import numpy as np

import support  # noqa: F401
from lato2 import surface
from lato2.errors import Rejected

TETRA = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]], dtype=np.float32)
# The second face has the wrong winding.
TETRA_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
PROJECTIVE_PLANE = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1],
                             [1, 2, 4], [2, 3, 5], [3, 4, 1], [4, 5, 2], [5, 1, 3]])
CORNERS = np.array(list(itertools.product((0, 1), repeat=3)))


def volume(vertices, faces):
    a, b, c = (vertices[faces[:, corner]].astype(np.float64) for corner in range(3))
    return np.sum(a * np.cross(b, c)) / 6


def sides(faces):
    return [(u, v) for a, b, c in faces.tolist() for u, v in ((a, b), (b, c), (c, a))]


class ClosedFaces(unittest.TestCase):
    """The same cases as the tests of the engine's checks in lato2.rs and topology.rs."""

    def assert_rejected(self, message, vertices, faces, **options):
        with self.assertRaisesRegex(Rejected, message):
            surface.closed_faces(np.asarray(vertices, dtype=np.float32), np.asarray(faces), **options)

    def test_winding_is_repaired_to_the_outside(self):
        for vertices in (TETRA, TETRA * [-1, 1, 1]):
            vertices = vertices.astype(np.float32)
            faces = surface.closed_faces(vertices, TETRA_FACES)
            self.assertAlmostEqual(volume(vertices, faces), 0.125 / 6)
            self.assertEqual(len(set(sides(faces))), 12)
            self.assertEqual(np.sort(faces).tolist(), np.sort(TETRA_FACES).tolist())

    def test_each_part_gets_its_own_winding(self):
        vertices = np.concatenate([TETRA * 0.5 - 0.5, TETRA * 0.5 + 0.1]).astype(np.float32)
        faces = surface.closed_faces(vertices, np.concatenate([TETRA_FACES, TETRA_FACES[:, ::-1] + 4]))
        for part in (faces[:4], faces[4:]):
            self.assertAlmostEqual(volume(vertices, part), 0.125 / 48)

    def test_open_and_crowded_edges_are_counted(self):
        self.assert_rejected("4 triangles with 4 boundary edges and 0 non-manifold edges",
                             np.eye(5, 3), [[0, 1, 2], [0, 1, 3], [0, 3, 2], [2, 3, 4]])
        self.assert_rejected("5 triangles with 0 boundary edges and 3 non-manifold edges",
                             TETRA, np.concatenate([TETRA_FACES, [[0, 1, 2]]]))
        # One edge with four triangles is one bad edge.
        self.assert_rejected("6 triangles with 2 boundary edges and 3 non-manifold edges",
                             np.concatenate([TETRA, [[0, 0, -0.5]]]),
                             np.concatenate([TETRA_FACES, [[0, 1, 4], [0, 1, 2]]]))

    def test_other_defects(self):
        self.assert_rejected("only 0 triangles", np.empty((0, 3)), np.empty((0, 3), dtype=int))
        self.assert_rejected("repeats a vertex", TETRA, np.concatenate([TETRA_FACES, [[1, 1, 2]]]))
        self.assert_rejected("not finite", TETRA * [np.nan, 1, 1], TETRA_FACES)
        self.assert_rejected("duplicate", np.concatenate([TETRA, TETRA[:3] + 0.1]),
                             np.concatenate([TETRA_FACES, [[4, 5, 6], [4, 6, 5]]]))
        self.assert_rejected("without a volume", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, 0]], TETRA_FACES)

    def test_a_surface_without_two_sides(self):
        self.assert_rejected("no consistent inside", np.random.default_rng(0).random((6, 3)), PROJECTIVE_PLANE)

    def test_parts_that_touch_in_a_vertex(self):
        vertices = np.concatenate([TETRA, -TETRA[1:]])
        other = np.where(TETRA_FACES > 0, TETRA_FACES + 3, 0)
        self.assert_rejected("touches itself", vertices, np.concatenate([TETRA_FACES, other]))

    def test_small_triangles_are_measured_against_the_bounds(self):
        # Split a side of the tetrahedron right next to a corner.
        vertices = np.concatenate([TETRA, [[1e-9, 0, 0]]]).astype(np.float32)
        faces = np.array([[0, 4, 2], [4, 1, 2], [0, 4, 3], [4, 1, 3], [0, 3, 2], [1, 2, 3]])
        self.assert_rejected("without an area", vertices, faces)
        surface.closed_faces(vertices, faces, diagonal=0.01)


def sphere(rings=12, around=24):
    """Vertices and the triangles between them, closed and wound to the outside."""
    angles = [(np.pi * r / rings, 2 * np.pi * a / around) for r in range(1, rings) for a in range(around)]
    vertices = [[np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)] for t, p in angles] + [[0, 1, 0], [0, -1, 0]]
    top, bottom = len(angles), len(angles) + 1
    faces = []
    for a in range(around):
        b = (a + 1) % around
        faces += [[top, b, a], [bottom, bottom - 1 - around + a, bottom - 1 - around + b]]
        for r in range(rings - 2):
            i, j, k, m = (r * around + a, r * around + b, (r + 1) * around + a, (r + 1) * around + b)
            faces += [[i, j, k], [j, m, k]]
    return np.array(vertices, dtype=np.float32) / 4, np.array(faces)


class Close(unittest.TestCase):
    def close(self, vertices, faces):
        vertices, faces, share = surface.close(vertices, faces)
        return vertices, surface.closed_faces(vertices, faces), share

    def test_a_closed_surface_stays_as_it_is(self):
        vertices, faces = sphere()
        closed, result, share = self.close(vertices, faces)
        self.assertEqual(share, 0)
        self.assertEqual((len(closed), result.tolist()), (len(vertices), faces.tolist()))

    def test_holes_are_filled(self):
        vertices, faces = sphere()
        expected = volume(vertices, faces)
        for seed in range(20):
            random = np.random.default_rng(seed)
            kept = np.delete(faces, random.choice(len(faces), 8, replace=False), axis=0)
            # The winding of the triangles is not known.
            flipped = random.random(len(kept)) < 0.5
            kept[flipped] = kept[flipped][:, ::-1]
            closed, result, share = self.close(vertices, kept)
            self.assertTrue(0 < share < surface.MAX_PATCHED)
            self.assertAlmostEqual(volume(closed, result), expected, places=3)

    def test_a_diagonal_that_is_an_edge_already_is_not_used(self):
        vertices, faces = sphere()
        hole = [face for face in faces.tolist() if not set(face) <= {0, 1, 24, 25}]
        # A tetrahedron outside of the sphere stands on each diagonal of the hole.
        count = len(vertices)
        spikes = np.array([[0.1, 0.4, 0], [0.1, 0.4, 0.05], [0.2, 0.4, 0], [0.2, 0.4, 0.05]], dtype=np.float32)
        ends = np.array([[0, 25, count, count + 1], [1, 24, count + 2, count + 3]])
        closed, result, _ = self.close(np.concatenate([vertices, spikes]),
                                       np.concatenate([hole, *(end[TETRA_FACES] for end in ends)]))
        # Four triangles meet in the middle of the hole, and the spikes got their own four corners.
        self.assertEqual((len(closed), len(result)), (count + 4 + 1 + 4, len(hole) + 4 + 8))

    def test_predictions_with_wrong_edges_are_repaired(self):
        vertices, faces = sphere()
        edges = {side for face in faces.tolist() for side in surface._sides(face)}
        for seed in range(20):
            random = np.random.default_rng(seed)
            # Missing edges, and wrong ones between vertices that are two edges apart.
            missing = random.choice(len(edges), 6, replace=False)
            wrong = [(v, v + 48) for v in random.choice(200, 4, replace=False).tolist()]
            predicted = np.array([edge for index, edge in enumerate(sorted(edges)) if index not in missing] + wrong)
            positions, result = surface.compact(vertices, surface.edges_to_faces(predicted, vertices))
            positions, result, _ = self.close(positions, result)
            self.assertAlmostEqual(volume(positions, result), volume(vertices, faces), places=2)

    def test_what_is_no_surface_is_dropped_or_separated(self):
        vertices, faces = sphere()
        loose = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], dtype=np.float32)
        _, result, share = self.close(np.concatenate([vertices, loose]),
                                      np.concatenate([faces, np.arange(3)[None] + len(vertices)]))
        self.assertEqual((share, len(result)), (0, len(faces)))

        both = np.concatenate([TETRA, -TETRA[1:]])
        other = np.where(TETRA_FACES > 0, TETRA_FACES + 3, 0)
        closed, result, _ = self.close(both, np.concatenate([TETRA_FACES, other]))
        self.assertEqual((len(closed), len(result)), (8, 8))

    def test_large_holes_are_not_made_up(self):
        vertices, faces = sphere()
        with self.assertRaisesRegex(Rejected, "holes of [0-9]+% of its surface"):
            surface.close(vertices, faces[len(faces) // 2:])
        # The projective plane has no inside, so closing it takes much of it away.
        with self.assertRaisesRegex(Rejected, "holes of"):
            surface.close(np.random.default_rng(0).random((6, 3)), PROJECTIVE_PLANE)


class EdgesToFaces(unittest.TestCase):
    def test_every_triangle_of_edges_becomes_a_face(self):
        edges = np.array(list(itertools.combinations(range(4), 2)))
        faces = surface.edges_to_faces(edges, TETRA)
        self.assertEqual(np.sort(faces).tolist(), [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])

    def test_open_rings_are_filled(self):
        # The twelve sides of a cube hold no triangle, but six rings of four.
        edges = np.array([(u, v) for u, v in itertools.combinations(range(8), 2)
                          if np.abs(CORNERS[u] - CORNERS[v]).sum() == 1])
        vertices = (CORNERS * 100).astype(np.int32)
        faces = surface.edges_to_faces(edges, vertices)
        self.assertEqual(len(faces), 12)
        faces = surface.closed_faces((vertices / 200).astype(np.float32), faces)
        self.assertAlmostEqual(volume(vertices / 200, faces), 0.125)

    def test_no_edges_and_crowded_edges(self):
        empty = np.empty((0, 2), dtype=np.int64)
        self.assertEqual(surface.edges_to_faces(empty, np.zeros((5, 3))).shape, (0, 3))
        everything = np.array(list(itertools.combinations(range(6), 2)))
        faces = surface.edges_to_faces(everything, np.zeros((6, 3)))
        self.assertEqual(len(faces), 20)
        with self.assertRaisesRegex(Rejected, "15 of the 15 predicted edges have more than two triangles"):
            surface.close(np.zeros((6, 3)), faces)
        with unittest.mock.patch.object(surface, "MAX_TRIANGLES", 10), self.assertRaisesRegex(Rejected, "more than 10"):
            surface.edges_to_faces(everything, np.zeros((6, 3)))

    def test_unused_vertices_are_dropped(self):
        vertices, faces = surface.compact(np.arange(15).reshape(5, 3), np.array([[4, 0, 2], [2, 0, 4]]))
        self.assertEqual(vertices[:, 0].tolist(), [0, 6, 12])
        self.assertEqual(faces.tolist(), [[2, 0, 1], [1, 0, 2]])


if __name__ == "__main__":
    unittest.main()
