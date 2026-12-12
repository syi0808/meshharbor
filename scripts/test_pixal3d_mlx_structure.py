import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None

SOURCE = Path(__file__).resolve().parents[1] / "crates/core/src/pixal3d_mlx_structure.py"
Structure = runpy.run_path(str(SOURCE))["_MeshHarborStructure"]


@unittest.skipUnless(np is not None, "requires NumPy")
class Pixal3dMlxStructureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.flow = self.root / "ss_flow_img_dit_1_3B_64_bf16.safetensors"
        self.decoder = self.root / "ss_dec_conv3d_16l8_fp16.safetensors"
        self.flow.touch()
        self.decoder.touch()
        self.previous = self.root / "structure.previous"
        self.next = self.root / "structure.next"
        self.mask = np.zeros((32, 32, 32), dtype=bool)
        self.mask[31, 31, 31] = self.mask[0, 0, 0] = self.mask[5, 9, 7] = True
        self.cache().save(self.mask)
        self.next.rename(self.previous)

    def cache(self, steps=12, strength=7.5, fov=0.85, version="a", feature=1, **overrides):
        defaults = dict(output=self.root / "result.glb", seed=42, ss_precision="float32",
                        quantize=0, compile_step=False, compile_transformer=True,
                        feature_cache_mb=256, conditioning_cache_mb=128, ffn_chunk_size=2048)
        return Structure(SimpleNamespace(**(defaults | overrides)),
                         dict(steps=steps, guidance_strength=strength), dict(fov=fov),
                         {"global": np.ones(1), "proj": np.array([feature])}, self.root, version)

    def test_round_trip_keeps_coordinate_order_and_ignores_downstream_changes(self):
        self.assertEqual(self.previous.stat().st_size, 4096 + 32)
        hit = self.cache(texture_steps=8, lr_steps=7, target_faces=20000).read()
        np.testing.assert_array_equal(hit, np.argwhere(self.mask))
        self.assertEqual(hit.dtype, np.argwhere(self.mask).dtype)

    def test_dependency_changes_and_disabled_cache_miss(self):
        for overrides in [
            dict(steps=8), dict(strength=3), dict(seed=43), dict(fov=1.0), dict(version="b"),
            dict(ss_precision="mixed"), dict(quantize=4), dict(feature=2), dict(feature_cache_mb=0),
            dict(conditioning_cache_mb=0), dict(compile_step=True), dict(compile_transformer=False),
            dict(ffn_chunk_size=0),
        ]:
            with self.subTest(**overrides):
                self.assertIsNone(self.cache(**overrides).read())
        self.cache(feature_cache_mb=0).save(self.mask)
        self.assertFalse(self.next.exists())
        self.flow.write_bytes(b"changed")
        self.assertIsNone(self.cache().read())
        self.cache().save(self.mask)
        self.next.replace(self.previous)
        self.decoder.unlink()
        self.assertIsNone(self.cache().read())

    def test_corrupt_or_incomplete_records_are_misses_and_empty_masks_are_not_saved(self):
        data = self.previous.read_bytes()
        for bad in (data[:-1], data + b"x", bytes(32) + data[32:], data[:-1] + bytes([data[-1] ^ 1])):
            self.previous.write_bytes(bad)
            self.assertIsNone(self.cache().read())
        self.previous.unlink()
        self.assertIsNone(self.cache().read())
        self.cache().save(np.zeros_like(self.mask))
        self.cache().save(self.mask[:2])
        self.assertFalse(self.next.exists())


if __name__ == "__main__":
    unittest.main()
