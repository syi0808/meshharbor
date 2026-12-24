"""Run the whole worker with tiny random models."""

import contextlib
import importlib.util
import io
import re
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import trimesh
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import fake_cumesh
import tiny
import worker
from trellis2.pipeline import Pipeline

HAS_MLX = importlib.util.find_spec("mlx") is not None


class WorkerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        tiny.write_model(self.folder)
        image = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
        image.paste((200, 120, 40, 255), (40, 30, 200, 170))
        image.save(self.folder / "image.png")

    def arguments(self, backend, **changes):
        values = dict(
            backend=backend, weights=self.folder, image=self.folder / "image.png",
            output=self.folder / "model.glb", seed=42, resolution=512, texture_size=256,
            target_faces=3000,
        )
        return Namespace(**{**values, **changes})

    def check(self, arguments, printed, fewest):
        lines = [f"progress {i}/6" for i in range(1, 7)]
        self.assertEqual(
            re.findall("^=== (.*) ===$", printed, re.M), ["generate_mesh", *lines, "pbr_export"]
        )
        mesh = trimesh.load(arguments.output, force="mesh")
        self.assertGreater(len(mesh.faces), fewest)
        self.assertLessEqual(float(np.abs(mesh.vertices).max()), 0.53)
        self.assertEqual(mesh.visual.uv.shape, (len(mesh.vertices), 2))
        self.assertGreaterEqual(float(mesh.visual.uv.min()), 0)
        self.assertLessEqual(float(mesh.visual.uv.max()), 1)
        material = mesh.visual.material
        self.assertEqual(material.baseColorTexture.size, (256, 256))
        self.assertEqual(material.metallicRoughnessTexture.size, (256, 256))
        self.assertGreater(float(np.asarray(material.baseColorTexture)[..., :3].std()), 1)
        return mesh

    def run_worker(self, arguments, fewest):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            worker.generate(arguments)
        return self.check(arguments, printed.getvalue(), fewest)

    @unittest.skipUnless(HAS_MLX and torch.backends.mps.is_available(), "needs MLX")
    def test_mlx(self):
        # Random weights make loose specks, and this exporter keeps only the largest.
        mesh = self.run_worker(self.arguments("trellis2-mlx"), fewest=5)
        self.assertLess(len(mesh.faces), 4500)
        self.assertTrue(mesh.visual.material.doubleSided)

    @unittest.skipUnless(importlib.util.find_spec("xatlas"), "needs xatlas")
    def test_cuda_path_on_the_cpu(self):
        with patch.dict(sys.modules, cumesh=fake_cumesh), patch.object(
            worker, "make_ops", lambda backend: tiny.CpuOps()
        ):
            mesh = self.run_worker(self.arguments("trellis2-cuda"), fewest=1000)
        self.assertFalse(mesh.visual.material.doubleSided)

    def test_a_seed_gives_the_same_result(self):
        image = worker.foreground(self.folder / "image.png")
        folders = self.folder / "model", self.folder / "dinov3"
        first, again = (
            Pipeline(tiny.CpuOps(), *folders, 512).run(image, 2**63 + 5) for _ in range(2)
        )
        other = Pipeline(tiny.CpuOps(), *folders, 512).run(image, 7)
        self.assertTrue(torch.equal(first.vertices, again.vertices))
        self.assertTrue(torch.equal(first.materials, again.materials))
        self.assertFalse(torch.equal(first.coords, other.coords))

    def test_missing_files_are_named(self):
        (self.folder / "model/ckpts/tex_slat_decoder.safetensors").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "tex_slat_decoder.safetensors"):
            Pipeline(tiny.CpuOps(), self.folder / "model", self.folder / "dinov3", 512)
        with self.assertRaisesRegex(ValueError, "256"):
            Pipeline(tiny.CpuOps(), self.folder / "model", self.folder / "dinov3", 256)

    def test_foreground(self):
        image = worker.foreground(self.folder / "image.png")
        self.assertEqual((image.mode, image.size), ("RGB", (160, 160)))
        self.assertEqual(image.getpixel((80, 80)), (200, 120, 40))
        self.assertEqual(image.getpixel((80, 5)), (0, 0, 0))
        Image.new("RGBA", (10, 10)).save(self.folder / "empty.png")
        with self.assertRaisesRegex(ValueError, "transparent"):
            worker.foreground(self.folder / "empty.png")


if __name__ == "__main__":
    unittest.main()
