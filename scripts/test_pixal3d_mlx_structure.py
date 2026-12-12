import hashlib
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
OVERLAY = runpy.run_path(str(SOURCE))
Structure = OVERLAY["_MeshHarborStructure"]
Latent = OVERLAY["_MeshHarborLatent"]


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

    def latent(self, parent, stage="lr", strength=7.5, feature=2, coords=None, **settings):
        args = dict(lr_steps=12, hr_steps=12, texture_steps=12, slat_precision="float32", resolution=512)
        return Latent(SimpleNamespace(**(args | settings)), stage, self.flow, parent,
                      {"guidance_strength": strength},
                      np.argwhere(self.mask) if coords is None else coords,
                      {"global": np.ones(1), "proj": np.array([feature])})

    def seed_chain(self):
        parent = self.cache()
        self.assertIsNotNone(parent.read())
        data = np.arange(96, dtype=np.float32).reshape(3, 32)
        data[0, 0] = -0.0
        for stage in ("lr", "hr", "texture"):
            child = self.latent(parent, stage)
            child.save(data)
            (self.root / (stage + ".next")).rename(self.root / (stage + ".previous"))
            parent = child
        return data

    def test_shape_and_texture_are_bit_exact_and_downstream_settings_preserve_prefix(self):
        data = self.seed_chain()
        parent = self.cache()
        parent.read()
        for stage in ("lr", "hr", "texture"):
            sample = self.latent(parent, stage, target_faces=1234, texture_size=1024)
            restored = sample.read()
            self.assertEqual(restored.shape, data.shape)
            self.assertEqual(restored.dtype, data.dtype)
            self.assertEqual(restored.tobytes(), data.tobytes())
            self.assertFalse((self.root / (stage + ".next")).exists())
            self.assertIsNone(self.latent(parent, stage, **{stage + "_steps": 8}).read())
            if stage != "texture":
                self.assertIsNotNone(self.latent(parent, stage, texture_steps=8).read())
            parent = sample

    def test_dependency_or_parent_change_misses_even_with_the_same_token_count(self):
        data = self.seed_chain()
        parent = self.cache()
        parent.read()
        for settings in [dict(strength=3), dict(feature=5), dict(coords=np.argwhere(self.mask)[::-1]),
                         dict(resolution=1024), dict(slat_precision="mixed")]:
            with self.subTest(**settings):
                self.assertIsNone(self.latent(parent, **settings).read())
        # Recomputing even identical bytes cannot revive a suffix on this job.
        lr = self.latent(parent)
        lr.save(data)
        self.assertIsNone(self.latent(lr, "hr").read())
        # Replacing the HR payload and its own checksum changes the texture key.
        lr = self.latent(parent)
        lr.read()
        hr = self.latent(lr, "hr")
        hr.save(data + 1)
        (self.root / "hr.next").replace(self.root / "hr.previous")
        hr = self.latent(lr, "hr")
        self.assertIsNotNone(hr.read())
        self.assertIsNone(self.latent(hr, "texture").read())
        self.flow.write_bytes(b"changed")
        self.assertIsNone(self.latent(parent).read())
        self.flow.unlink()
        self.assertIsNone(self.latent(parent).read())

    def test_latent_limits_apply_on_read_and_write(self):
        data = self.seed_chain()
        limit = 4128 + 32 + data.nbytes
        for budget in [0, 4127, limit - 1, limit]:
            with self.subTest(budget=budget):
                parent = self.cache(feature_cache_mb=budget / 1024 ** 2)
                parent.read()
                lr = self.latent(parent)
                self.assertEqual(lr.read() is not None, budget == limit)
                if budget < limit:
                    lr.save(data)
                    self.assertFalse((self.root / "lr.next").exists())
                self.assertIsNone(self.latent(lr, "hr").read())
        parent = self.cache()
        parent.read()
        oversized = self.latent(parent, coords=np.zeros((32 ** 3 + 1, 3), dtype=np.int32))
        self.assertIsNone(oversized.key)

    def test_malformed_and_nonfinite_latents_cannot_be_reused(self):
        data = self.seed_chain()
        parent = self.cache()
        parent.read()
        path = self.root / "lr.previous"
        valid = path.read_bytes()
        data[0, 0] = np.nan
        invalid = data.tobytes()
        key = self.latent(parent).key
        for bad in [valid[:-1], valid + b"x", bytes(32) + valid[32:],
                    hashlib.sha256(key + invalid).digest() + invalid]:
            path.write_bytes(bad)
            self.assertIsNone(self.latent(parent).read())
        for bad in [data, np.ones((3, 32), dtype=np.float16), np.ones((2, 32), dtype=np.float32)]:
            self.latent(parent).save(bad)
            self.assertFalse((self.root / "lr.next").exists())


if __name__ == "__main__":
    unittest.main()
