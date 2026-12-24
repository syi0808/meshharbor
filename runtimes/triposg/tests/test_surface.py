"""The surface of fields whose shape is known."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triposg import surface

CENTER = np.array([0.1, -0.2, 0.3])


class Ball:
    """Counts the points at which it is asked for its value."""

    def __init__(self, radius=0.5, steepness=40):
        self.radius, self.steepness, self.points = radius, steepness, 0

    def __call__(self, points):
        self.points += len(points)
        distance = np.linalg.norm(points - CENTER, axis=1)
        return (self.steepness * (self.radius - distance)).astype(np.float32)


def volume(vertices, faces):
    first, second, third = (vertices[faces[:, corner]].astype(np.float64) for corner in range(3))
    return np.einsum("ij,ij->i", first, np.cross(second, third)).sum() / 6


def open_edges(faces):
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return (np.unique(edges, axis=0, return_counts=True)[1] != 2).sum()


class SurfaceTest(unittest.TestCase):
    def test_a_ball_is_closed_faces_outwards_and_is_in_its_place(self):
        ball = Ball()
        vertices, faces = surface.extract(ball, 256)
        np.testing.assert_allclose(np.linalg.norm(vertices - CENTER, axis=1), 0.5, atol=1e-3)
        self.assertEqual(open_edges(faces), 0)
        self.assertAlmostEqual(volume(vertices, faces) / (4 / 3 * np.pi * 0.5**3), 1, delta=0.01)
        self.assertLess(ball.points, 0.4 * 256**3)

    def test_the_way_from_coarse_to_fine_changes_nothing(self):
        # A field so steep that no value of the first grid is close to zero.
        for steepness in (40, 100_000):
            with patch.object(surface, "COARSE", 32):
                vertices, faces = surface.extract(Ball(steepness=steepness), 128)
            expected = surface.extract(Ball(steepness=steepness), 128)
            np.testing.assert_allclose(vertices, expected[0], atol=1e-6)
            np.testing.assert_array_equal(faces, expected[1])

    def test_thin_parts_between_the_points_of_the_first_grid_are_found(self):
        # A plate that is a third of a coarse cell thick, with the slope of real fields.
        cell = 2 * surface.BOUND / surface.COARSE
        slope = 700 / (2 * surface.BOUND)

        def plate(points):
            outside = np.abs(points - [0.5 * cell, 0, 0]) - [cell / 6, 0.5, 0.5]
            return (-slope * outside.max(axis=1)).astype(np.float32)

        vertices, faces = surface.extract(plate, 256)
        self.assertEqual(open_edges(faces), 0)
        self.assertAlmostEqual(volume(vertices, faces) / (cell / 3), 1, delta=0.05)

    def test_a_field_without_a_surface(self):
        for value in (-1.0, 1.0, np.nan):
            with self.assertRaisesRegex(ValueError, "no surface"):
                surface.extract(lambda points: np.full(len(points), value, dtype=np.float32), 128)

    def test_simplify(self):
        vertices, faces = surface.extract(Ball(), 128)
        same = surface.simplify(vertices, faces, len(faces))
        self.assertIs(same[1], faces)
        vertices, faces = surface.simplify(vertices, faces, 1000)
        self.assertLessEqual(len(faces), 1000)
        self.assertEqual(open_edges(faces), 0)
        np.testing.assert_allclose(np.linalg.norm(vertices - CENTER, axis=1), 0.5, atol=0.02)


if __name__ == "__main__":
    unittest.main()
