import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import support
import worker
from geosam2 import lift, separator, tracker
from geosam2.views import Views


class SeparatorTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for module in ("geosam2.views", "geosam2.separator"):
            patch = mock.patch(f"{module}.IMAGE_SIZE", support.SIZE)
            patch.start()
            self.addCleanup(patch.stop)
        self.views = support.write_views(self.root / "views")
        self.network = support.RightHalf()
        self.separator = separator.Separator(self.network)

    def test_positions_and_projection_are_inverse(self):
        normals, view = Views(self.views).read(3)
        positions = view.positions()
        surface = view.depth < 100
        x, y, depth = view.project(positions[surface])
        row, column = np.nonzero(surface)
        np.testing.assert_allclose(x * support.SIZE, column + 0.5, atol=1e-4)
        np.testing.assert_allclose(y * support.SIZE, row + 0.5, atol=1e-4)
        np.testing.assert_allclose(depth, 2, atol=1e-6)
        self.assertFalse(positions[~surface].any())
        # Without a surface, normals are drawn on white.
        np.testing.assert_allclose(normals[0, 0], (1 - np.array((0.485, 0.456, 0.406))) / (0.229, 0.224, 0.225), 1e-5)

    def test_a_view_is_looked_at_once(self):
        mask = self.separator.select(self.views, 2, [(40, 30)])
        self.assertEqual(mask.sum(), 16 * 32)
        self.assertTrue(mask[30, 40] and not mask[30, 20])
        self.separator.select(self.views, 2, [(40, 30)], [(20, 20)])
        self.assertEqual(self.network.encoded, 1)
        self.separator.separate(self.views, 2, [(40, 30)])
        self.assertEqual(self.network.encoded, 12)
        self.separator.select(support.write_views(self.root / "other"), 2, [(40, 30)])
        self.assertEqual(self.network.encoded, 13)

    def test_the_part_is_separated(self):
        binary, report = self.separator.separate(self.views, 0, [(40, 30)])
        self.assertTrue(binary.startswith(b"glTF"))
        self.assertEqual(report, {
            "unobserved_triangles": 1, "triangles": 5, "parts": 2, "triangles_per_part": {0: 3, 1: 2},
        })

    def test_bad_selections(self):
        for view, include, exclude in (
            (12, [(1, 1)], []), (0, [], [(1, 1)]), (0, [(64, 1)], []), (0, [(1, 1)], [(-1, 1)]),
            (0, [(1, 1)] * 10, [(1, 1)] * 7),
        ):
            with self.assertRaisesRegex(ValueError, "1 to 16 clicks"):
                self.separator.select(self.views, view, include, exclude)
        with mock.patch.object(self.network, "track", return_value=(np.zeros((64, 64)), None, None)):
            with self.assertRaisesRegex(ValueError, "No part was found"):
                self.separator.select(self.views, 0, [(1, 1)])
        with mock.patch.object(lift, "label_triangles", return_value=np.full(5, lift.REST)):
            with self.assertRaisesRegex(ValueError, "all or none"):
                self.separator.separate(self.views, 0, [(1, 1)])

    def test_views_must_be_complete(self):
        (self.views / "normal_0004.webp").write_bytes((self.views / "mesh.glb").read_bytes())
        with self.assertRaises(OSError):
            Views(self.views).read(4)
        (self.views / "meta.json").write_text(json.dumps({
            **json.loads((self.views / "meta.json").read_text()), "transforms": [np.eye(4).tolist()] * 11,
        }))
        with self.assertRaisesRegex(ValueError, "12 views"):
            Views(self.views)

    def test_the_server_answers_line_by_line(self):
        selection = {"views": str(self.views), "view": 0, "include": [[40, 30]], "exclude": []}
        output = self.root / "split.glb"
        requests = [
            {"preview": selection},
            {"preview": {**selection, "view": 99}},
            {"preview": {**selection, "unknown": 1}},
            {"separate": selection, "output": str(output)},
            {"separate": selection, "output": str(output)},
        ]
        answers = io.StringIO()
        with mock.patch("traceback.print_exc"):
            worker.serve(self.separator, ["not JSON\n", *map(json.dumps, requests)], answers)
        broken, preview, outside, unknown, separated, again = map(json.loads, answers.getvalue().splitlines())
        for failed in (broken, outside, unknown, again):
            self.assertEqual(list(failed), ["error"])

        from PIL import Image
        with Image.open(io.BytesIO(base64.b64decode(preview["mask"]))) as picture:
            alpha = np.asarray(picture.convert("RGBA"))[..., 3]
        self.assertEqual((alpha[30, 40], alpha[30, 20], (alpha > 0).sum()), (255, 0, 16 * 32))
        self.assertEqual(separated["triangles_per_part"], {"0": 3, "1": 2})
        self.assertTrue(output.read_bytes().startswith(b"glTF"))
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["split.glb", "views"])


class VoteTest(unittest.TestCase):
    def test_vote(self):
        unseen, part, rest = lift.UNSEEN, lift.PART, lift.REST
        for labels, expected in (
            ((unseen,) * 4, unseen),
            ((unseen, unseen, unseen, part), part),
            ((rest, part, part, unseen), part),
            ((part, rest, rest, unseen), rest),
            # Upstream's helper decides a tie by the order of the labels.
            ((part, rest, unseen, unseen), rest),
            ((rest, part, unseen, unseen), part),
            ((rest, part, part, rest), part),
        ):
            self.assertEqual(lift.vote(np.array([labels], dtype=np.uint8)).tolist(), [expected], labels)


class TrackerTest(unittest.TestCase):
    """The order of views and memories is the one that GeoSAM2 was published with."""

    def follow(self, start):
        class Network:
            def __init__(self):
                self.calls = []

            def show(self, features, mask):
                return None, "shown", "shown"

            def track(self, view, memories, pointers, span):
                self.calls.append((view, dict(memories), dict(pointers), span))
                return np.zeros(1), view, view

        network = Network()
        self.assertEqual(len(tracker.follow(network, lambda view: view, start, None)), 12)
        return network.calls

    def test_from_the_first_view(self):
        calls = self.follow(0)
        self.assertEqual([call[0] for call in calls], list(range(12)))
        self.assertEqual(calls[0], (0, {6: "shown"}, {1: "shown"}, 12))
        self.assertEqual(calls[2], (2, {6: "shown", 0: 1, 1: 0}, {3: "shown", 2: 0, 1: 1}, 12))
        self.assertEqual(calls[11][1], {6: "shown", 0: 10, 1: 9, 2: 8, 3: 7, 4: 6, 5: 5})
        self.assertEqual(calls[11][2], {12: "shown", **{age: 11 - age for age in range(1, 12)}})

    def test_from_a_later_view(self):
        calls = self.follow(3)
        self.assertEqual([call[0] for call in calls], [3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2])
        self.assertEqual(calls[0], (3, {6: "shown"}, {1: "shown"}, 12))
        # The count of frames starts again, and with it the pointers but not the memories.
        self.assertEqual(calls[9], (0, {6: "shown", 0: 11, 1: 10, 2: 9, 3: 8, 4: 7, 5: 6}, {}, 12))
        self.assertEqual(calls[11], (2, {6: "shown", 0: 1, 1: 0, 2: 11, 3: 10, 4: 9, 5: 8}, {1: 1, 2: 0}, 12))


if __name__ == "__main__":
    unittest.main()
