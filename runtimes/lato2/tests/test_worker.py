"""The whole worker with tiny random models, and its retries, output and errors."""

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import support
from lato2 import backends, checkpoints, image_input, pipeline
from lato2.errors import Rejected

spec = importlib.util.spec_from_file_location("lato2_worker", support.RUNTIME / "worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

TETRA = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]], dtype=np.float32)
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
FAST = {"STRUCTURE": {**pipeline.STRUCTURE, "steps": 2}, "VERTEX": {**pipeline.VERTEX, "steps": 2},
        "TOPOLOGY": {"steps": 2}}


def write_input(directory, mode, cut_out=False):
    if mode == "mesh":
        path = directory / "source.obj"
        pipeline.write_obj(path, TETRA * 7 + 3, FACES)
        return path
    pixels = np.zeros((90, 120, 4), dtype=np.uint8)
    pixels[..., 3] = 0 if cut_out else 255
    pixels[20:70, 30:80] = [230, 60, 40, 255]
    path = directory / "source.png"
    Image.fromarray(pixels).save(path)
    return path


class TemporaryDirectory(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)


class Retries(TemporaryDirectory):
    def generate(self, outcomes, seed=7):
        """Run with a pipeline that gives one of `outcomes` for each seed."""
        seeds = []

        def sample(conditioning, current, vertex_count):
            seeds.append(current)
            outcome = outcomes[len(seeds) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        fake = SimpleNamespace(sample=sample, backend=SimpleNamespace(release=lambda: None))
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            done = pipeline.generate(fake, SimpleNamespace(diagonal=None), self.directory, seed, len(outcomes), 9)
        result = json.loads((self.directory / "result.json").read_text(encoding="utf-8"))
        return done, seeds, result, log.getvalue()

    def names(self):
        return sorted(path.name for path in self.directory.iterdir())

    def test_the_next_seeds_are_tried_until_a_mesh_is_closed(self):
        done, seeds, result, log = self.generate([Rejected("empty"), (TETRA, FACES[:3]), (TETRA, FACES), None])
        self.assertTrue(done)
        self.assertEqual(seeds, [7, 8, 9])
        self.assertEqual(self.names(), ["mesh.obj", "result.json"])
        self.assertEqual((result["seed"], result["attempts"], result["vertices"], result["faces"]), (9, 3, 4, 4))
        self.assertEqual([entry["seed"] for entry in result["rejected"]], [7, 8])
        self.assertEqual(result["rejected"][0]["reason"], "empty")
        self.assertIn("holes of 37%", result["rejected"][1]["reason"])
        self.assertIn("=== mesh_export ===", log)

    def test_the_prediction_is_the_obj_that_the_engine_reads(self):
        vertices = (TETRA * np.float32(0.9999) - np.float32(1e-7)).astype(np.float32)
        self.generate([(vertices, FACES)])
        lines = (self.directory / "mesh.obj").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(lines), 8)
        for line in lines[:4]:
            self.assertRegex(line, r"^v( -?\d[\d.e+-]*){3}$")
        for line in lines[4:]:
            self.assertRegex(line, r"^f( \d+){3}$")
        parsed = np.array([line.split()[1:] for line in lines[:4]], dtype=np.float32)
        np.testing.assert_array_equal(parsed, vertices)
        self.assertEqual({int(index) for line in lines[4:] for index in line.split()[1:]}, {1, 2, 3, 4})

    def test_the_last_rejected_mesh_is_kept_when_no_seed_works(self):
        done, seeds, result, log = self.generate([(TETRA, FACES[:3]), (TETRA + 0.01, FACES[1:]), Rejected("no cells")])
        self.assertFalse(done)
        self.assertEqual(self.names(), ["rejected.obj", "result.json"])
        self.assertIsNone(result["seed"])
        self.assertEqual([entry["seed"] for entry in result["rejected"]], [7, 8, 9])
        self.assertIn("v 0.01 0.01 0.01\n", (self.directory / "rejected.obj").read_text(encoding="ascii"))
        # The engine shows the last line of this form.
        problem = [line for line in log.splitlines() if re.match(r"\[E\|\d\d:\d\d:\d\d\|lato2\] ", line)]
        self.assertEqual(len(problem), 1)
        self.assertIn("no closed mesh with seeds 7 to 9. The last one was rejected: no cells", problem[0])

    def test_other_errors_end_the_run(self):
        with self.assertRaisesRegex(MemoryError, "too much"):
            self.generate([MemoryError("too much"), (TETRA, FACES)])


@contextlib.contextmanager
def tiny_worker(backend):
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(checkpoints, "DINO_ARGS", support.DINO_ARGS))
        for name, value in FAST.items():
            stack.enter_context(patch.object(pipeline, name, value))
        stack.enter_context(patch.object(backends, "create", lambda name: backend()))
        yield


class WholeRuns(TemporaryDirectory):
    """Random models give no closed mesh, so these runs check everything up to the topology."""

    BACKENDS = {"cuda": lambda: backends.TorchBackend("cpu")}
    if support.HAS_MLX:
        BACKENDS["mlx"] = backends.MlxBackend

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.weights = Path(directory.name)
        support.write_weights(cls.weights)
        modules = tempfile.TemporaryDirectory()
        cls.addClassCleanup(modules.cleanup)
        offline = patch.dict(os.environ, HF_MODULES_CACHE=modules.name, HF_HOME=modules.name, HF_HUB_OFFLINE="1")
        offline.start()
        cls.addClassCleanup(offline.stop)

    def run_worker(self, backend, mode, *extra, cut_out=False):
        out = self.directory / f"out-{backend}-{mode}-{cut_out}"
        arguments = worker.parse_arguments([
            "--backend", backend, "--mode", mode, "--input", str(write_input(self.directory, mode, cut_out)),
            "--out-dir", str(out), "--weights", str(self.weights), "--seed", "5", "--vert-num", "30", *extra])
        log = io.StringIO()
        with tiny_worker(self.BACKENDS[backend]), contextlib.redirect_stdout(log):
            done = worker.run(arguments)
        return done, out, json.loads((out / "result.json").read_text(encoding="utf-8")), log.getvalue()

    def test_runs_report_their_stages_and_steps_and_repeat_only_the_sampling(self):
        attempt = ["vertex_flow", "vertex_decode", "topology_flow", "topology_decode"]
        expected = {
            ("mesh", False): (["mesh_conditioning", "dino_features"], attempt),
            ("image", False): (["background_removal", "dino_features"], ["sparse_structure", *attempt]),
            ("image", True): (["dino_features"], ["sparse_structure", *attempt]),
        }
        for backend in self.BACKENDS:
            for (mode, cut_out), (once, repeated) in expected.items():
                with self.subTest(backend=backend, mode=mode, cut_out=cut_out):
                    done, out, result, log = self.run_worker(backend, mode, "--attempts", "2", cut_out=cut_out)
                    self.assertFalse(done)
                    self.assertEqual([entry["seed"] for entry in result["rejected"]], [5, 6])
                    self.assertRegex(result["rejected"][1]["reason"], "not closed|triangles")
                    self.assertFalse((out / "mesh.obj").exists())
                    stages = re.findall(r"^=== (\w+) ===$", log, re.MULTILINE)
                    self.assertEqual(stages, once + repeated * 2)
                    steps = re.findall(r"^=== progress (\d/\d) ===$", log, re.MULTILINE)
                    self.assertEqual(steps, ["0/2", "1/2", "2/2"] * (len(repeated) - 2) * 2)

    def test_a_seed_gives_the_same_mesh_as_any_attempt(self):
        for backend in self.BACKENDS:
            with self.subTest(backend=backend):
                _, out, _, _ = self.run_worker(backend, "image", "--attempts", "2", cut_out=True)
                second = (out / "rejected.obj").read_bytes()
                _, out, _, _ = self.run_worker(backend, "image", "--seed", "6", cut_out=True)
                self.assertEqual((out / "rejected.obj").read_bytes(), second)

    def test_a_closed_prediction_is_accepted(self):
        with patch.object(pipeline.Pipeline, "sample", return_value=(TETRA, FACES)):
            done, out, result, _ = self.run_worker("cuda", "mesh")
        self.assertTrue(done)
        self.assertEqual(result, {"seed": 5, "attempts": 1, "rejected": [], "vertices": 4, "faces": 4, "patched": 0})
        self.assertTrue((out / "mesh.obj").is_file())

    def test_background_is_removed_by_the_model_of_the_weights(self):
        with tiny_worker(self.BACKENDS["cuda"]), contextlib.redirect_stdout(io.StringIO()), torch.inference_mode():
            runs = pipeline.Pipeline(self.weights, backends.TorchBackend("cpu"))
            # The object is red on black, and the stand-in's matte is the red channel.
            with patch.object(runs, "_features", side_effect=lambda pixels: pixels):
                for cut_out in (False, True):
                    path = write_input(self.directory, "image", cut_out)
                    pixels = runs.condition_image(path).features
                    self.assertEqual(pixels.shape, (518, 518, 3))
                    self.assertFalse(pixels[:10].any())
                    np.testing.assert_allclose(pixels[259, 259], [230, 60, 40], atol=2)

    def test_checkpoints_that_do_not_belong_together_are_refused(self):
        with patch.dict(support.SETTINGS["voxel_encoder"], resolution=4), \
                tempfile.TemporaryDirectory() as directory:
            support.write_weights(Path(directory))
            with self.assertRaisesRegex(ValueError, "do not belong together"):
                pipeline.Pipeline(Path(directory), backends.TorchBackend("cpu"))


class Images(TemporaryDirectory):
    def test_large_images_shrink_and_transparency_decides_about_the_background(self):
        for mode, color, cut_out in (("RGB", (9, 9, 9), False), ("RGBA", (9, 9, 9, 255), False),
                                     ("RGBA", (9, 9, 9, 40), True), ("LA", (9, 40), True), ("L", 9, False)):
            with self.subTest(mode=mode, color=color):
                path = self.directory / "image.png"
                Image.new(mode, (2048, 512), color).save(path)
                image = image_input.load(path)
                self.assertEqual(image.size, (1024, 256))
                self.assertEqual(image_input.is_cut_out(image), cut_out)

    def test_crop_centers_the_object_on_black(self):
        pixels = np.zeros((100, 300, 4), dtype=np.uint8)
        pixels[..., :3] = 200
        pixels[30:71, 210:251, 3] = 255
        crop = image_input.crop_foreground(Image.fromarray(pixels), 48)
        self.assertEqual((crop.shape, crop.dtype), ((48, 48, 3), np.uint8))
        self.assertFalse(crop[:3].any() or crop[:, -3:].any())
        self.assertTrue((crop[6:42, 6:42] > 190).all())
        for alpha, message in ((0, "No object"), (100, "No object")):
            pixels[..., 3] = alpha
            with self.assertRaisesRegex(ValueError, message):
                image_input.crop_foreground(Image.fromarray(pixels), 48)
        pixels[5, 5, 3] = 255
        with self.assertRaisesRegex(ValueError, "too small"):
            image_input.crop_foreground(Image.fromarray(pixels), 48)


class Command(TemporaryDirectory):
    def run_worker(self, *arguments):
        return subprocess.run([sys.executable, "-E", "-s", "-B", str(support.RUNTIME / "worker.py"), *map(str, arguments)],
                              capture_output=True, text=True, timeout=120, cwd=self.directory)

    def options(self, mode="mesh", backend="cuda"):
        return ["--backend", backend, "--mode", mode, "--input", write_input(self.directory, mode),
                "--out-dir", self.directory / "out", "--weights", self.directory / "weights"]

    def test_missing_files_are_named_without_a_download(self):
        result = self.run_worker(*self.options("image"))
        self.assertEqual(result.returncode, 1)
        self.assertRegex(result.stdout, r"\[E\|\S+\] FileNotFoundError: LATO.2 model files are missing: lato2/vflow.pt")
        self.assertIn("rembg/BiRefNet/birefnet.py", result.stdout)
        self.assertFalse((self.directory / "out").exists())

    @unittest.skipIf(torch.cuda.is_available(), "PyTorch can use CUDA here")
    def test_cuda_backend_needs_a_gpu(self):
        with patch.object(support, "DINO_ARGS", dict(support.DINO_ARGS)):
            support.write_weights(self.directory / "weights")
        result = self.run_worker(*self.options())
        self.assertEqual(result.returncode, 1)
        self.assertIn("requires CUDA-enabled PyTorch and an NVIDIA GPU", result.stdout)

    def test_wrong_arguments_exit_with_2(self):
        for extra in (["--seed", "-1"], ["--seed", str(2 ** 32)], ["--attempts", "0"], ["--vert-num", "0"],
                      ["--mode", "text"], ["--backend", "cpu"]):
            with self.subTest(extra=extra):
                self.assertEqual(self.run_worker(*self.options(), *extra).returncode, 2)


if __name__ == "__main__":
    unittest.main()
