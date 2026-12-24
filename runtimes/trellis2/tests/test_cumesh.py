"""The Python part of the CUDA extension, with a stand-in for the compiled part."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

PACKAGE = Path(__file__).resolve().parents[1] / "native/cumesh/cumesh/__init__.py"


class FakeMesh:
    def __init__(self, counts):
        self.counts = counts
        self.thresholds = []

    def num_faces(self):
        return self.counts[0]

    def simplify_step(self, length, skinny, threshold, timing):
        self.thresholds.append(threshold)
        if len(self.counts) > 1:
            self.counts.pop(0)
        return 0, self.counts[0]


class CuMeshTest(unittest.TestCase):
    def mesh(self, counts=(0,)):
        fake = types.ModuleType("cumesh._C")
        fake.CuMesh = lambda: FakeMesh(list(counts))
        spec = importlib.util.spec_from_file_location(
            "cumesh", PACKAGE, submodule_search_locations=[]
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"cumesh": module, "cumesh._C": fake}):
            spec.loader.exec_module(module)
        return module.CuMesh()

    def test_simplify_raises_the_threshold_when_it_stalls(self):
        mesh = self.mesh([1000, 600, 599, 300])
        mesh.simplify(400)
        self.assertEqual(mesh.cu_mesh.thresholds, [1e-8, 1e-8, 1e-7])

    def test_simplify_stops_when_nothing_is_left_to_collapse(self):
        mesh = self.mesh([1000, 50])
        mesh.simplify(4)
        self.assertGreater(mesh.cu_mesh.thresholds[-1], 1e3)
        mesh = self.mesh([10])
        mesh.simplify(10)
        self.assertEqual(mesh.cu_mesh.thresholds, [])

    def test_wrong_arrays_are_refused(self):
        faces = torch.zeros(1, 3, dtype=torch.int32)
        with self.assertRaises(ValueError):
            self.mesh().init(torch.zeros(3, 3, dtype=torch.float64), faces)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            self.mesh().init(torch.zeros(3, 3), faces)


if __name__ == "__main__":
    unittest.main()
