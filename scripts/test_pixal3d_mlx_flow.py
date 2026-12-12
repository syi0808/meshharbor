"""Small, model-free parity tests. Run with the managed MLX interpreter on macOS."""

import runpy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
load_flow = runpy.run_path(str(ROOT / "crates/core/src/pixal3d_mlx_flow.py"))["_meshharbor_load_flow"]

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    mx = None


@unittest.skipUnless(mx, "requires the MLX runtime")
class Pixal3dMlxFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "runtimes/pixal3d/mlx/upstream"))
        cls.addClassCleanup(sys.path.pop, 0)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = str(Path(directory.name) / "fixture.safetensors")
        self.weights = {
            "weight": mx.array([[1.0001, -0.33333], [0.1, 0.0]]),
            "bias": mx.array([1.1, 2.2], dtype=mx.float16),
            "rope_phases": mx.zeros((2, 3)),
        }

    def test_same_values_and_precision_as_pinned_streaming_loader(self):
        from pixalmlx.weight_loader import load_weights

        mx.save_safetensors(self.checkpoint, self.weights)
        for target in (None, mx.float16, mx.float32):
            kwargs = dict(streaming=True, verbose=False, target_dtype=target)
            pinned, managed = nn.Linear(2, 2), nn.Linear(2, 2)
            load_weights(pinned, self.checkpoint, **kwargs)
            load_flow(managed, self.checkpoint, **kwargs)
            for key in ("weight", "bias"):
                self.assertEqual(pinned[key].dtype, managed[key].dtype)
                self.assertEqual(pinned[key].tolist(), managed[key].tolist())

    def test_missing_or_mismatched_weights_are_not_silently_initialized(self):
        for change in ({"weight": mx.zeros((2, 3))}, {"bias": mx.zeros((2, 1, 1))}, {}):
            with self.subTest(keys=list(change)):
                weights = self.weights | change
                if not change:
                    del weights["bias"]
                mx.save_safetensors(self.checkpoint, weights)
                with self.assertRaises(ValueError):
                    load_flow(nn.Linear(2, 2), self.checkpoint, streaming=True, verbose=False)


if __name__ == "__main__":
    unittest.main()
