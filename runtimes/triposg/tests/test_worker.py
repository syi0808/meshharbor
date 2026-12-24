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
import tiny
import worker
from triposg import pipeline as pipeline_module
from triposg.backends.torch_ops import TorchOps
from triposg.pipeline import Pipeline, preprocess

HAS_MLX = importlib.util.find_spec("mlx") is not None


class WorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        tiny.write_model(cls.folder / "model")
        fewer_steps = patch.object(pipeline_module, "STEPS", 8)
        fewer_steps.start()
        cls.addClassCleanup(fewer_steps.stop)
        image = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
        image.paste((200, 120, 40, 255), (40, 30, 200, 170))
        image.save(cls.folder / "image.png")

    def run_worker(self, backend):
        arguments = Namespace(
            backend=backend, weights=self.folder, image=self.folder / "image.png",
            output=self.folder / f"{backend}.glb", seed=42, resolution=64, target_faces=3000,
        )
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            worker.generate(arguments)
        steps = [f"progress {step}/8" for step in range(1, 9)]
        self.assertEqual(
            re.findall("^=== (.*) ===$", printed.getvalue(), re.M),
            ["generate_mesh", *steps, "shape_decode", "mesh_export"],
        )
        mesh = trimesh.load(arguments.output, force="mesh")
        self.assertGreater(len(mesh.faces), 100)
        self.assertLessEqual(len(mesh.faces), 3000)
        self.assertLessEqual(float(np.abs(mesh.vertices).max()), 1.05)

    @unittest.skipUnless(HAS_MLX, "needs MLX")
    def test_mlx(self):
        self.run_worker("triposg-mlx")

    def test_cuda_path_on_the_cpu(self):
        with patch.object(worker, "make_ops", lambda backend: TorchOps("cpu")):
            self.run_worker("triposg-cuda")

    def test_a_seed_gives_the_same_result(self):
        pipeline = Pipeline(TorchOps("cpu"), self.folder / "model", "float32")
        features = pipeline.encode(worker.foreground(self.folder / "image.png"))
        first, again, other = (pipeline.sample(features, seed) for seed in (2**63 + 5, 2**63 + 5, 7))
        self.assertTrue(torch.equal(first, again))
        self.assertFalse(torch.allclose(first, other))

    def test_a_missing_file_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            tiny.write_model(Path(folder) / "model")
            (Path(folder) / "model/vae/config.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "vae/config.json"):
                Pipeline(TorchOps("cpu"), Path(folder) / "model")

    def test_foreground(self):
        image = worker.foreground(self.folder / "image.png")
        self.assertEqual((image.mode, image.size), ("RGB", (192, 192)))
        self.assertEqual(image.getpixel((96, 96)), (200, 120, 40))
        self.assertEqual(image.getpixel((96, 5)), (255, 255, 255))
        pixels = preprocess(image, tiny.PREPROCESSOR)
        self.assertEqual((pixels.shape, pixels.dtype), ((3, 56, 56), np.float32))
        middle = (np.array([200, 120, 40]) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        np.testing.assert_allclose(pixels[:, 28, 28], middle, atol=1e-5)
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGBA", (10, 10)).save(f"{folder}/empty.png")
            with self.assertRaisesRegex(ValueError, "transparent"):
                worker.foreground(f"{folder}/empty.png")


if __name__ == "__main__":
    unittest.main()
