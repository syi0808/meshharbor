import io
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import support

WORKER = support.RUNTIME / "worker.py"
STAGES = ["text_conditioning", "generate_structure", "generate_latents", "generate_mesh"]


class InputTests(unittest.TestCase):
    def test_prompt_validation_counts_utf8_bytes(self):
        read_prompt = runpy.run_path(str(WORKER))["read_prompt"]
        for raw in (b"  ", b"cup\0", ("가" * 1366).encode()):
            with self.subTest(length=len(raw)), \
                    patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(raw))), \
                    self.assertRaises(ValueError):
                read_prompt()
        with patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"x" * 4096))):
            self.assertEqual(len(read_prompt()), 4096)

    def test_missing_files_are_named_before_anything_loads(self):
        from trellis_text.pipeline import generate

        with tempfile.TemporaryDirectory() as empty, self.assertRaisesRegex(FileNotFoundError, "slat_dec_mesh"):
            generate(None, Path(empty), "cup")


@unittest.skipUnless(support.HAS_TORCH, support.NEEDS_TORCH)
class PipelineTests(unittest.TestCase):
    """Every stage with tiny random models, from the prompt to the GLB file."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.weights = Path(cls.directory.name) / "weights"
        cls.weights.mkdir()
        support.write_weights(cls.weights)

    def check(self, log, output, stages):
        import trimesh

        names = [name for name in re.findall(r"^=== (.+) ===$", log, re.M) if not name.startswith("progress")]
        self.assertEqual(names, stages)
        self.assertEqual(log.count("=== progress 3/3 ==="), 2)
        mesh = trimesh.load(output, force="mesh")
        self.assertGreater(len(mesh.faces), 0)
        return mesh

    def test_pytorch_stages_on_the_cpu(self):
        import trimesh

        from trellis_text.pipeline import export_mesh, generate
        from trellis_text.torch_backend.backend import TorchBackend

        meshes = []
        for attempt, seed in enumerate((7, 7, 8)):
            output = Path(self.directory.name) / f"torch{attempt}.glb"
            with redirect_stdout(io.StringIO()) as log:
                decoded = generate(TorchBackend(self.weights, seed, "cpu"), self.weights, "blue cup")
            export_mesh(*decoded, 1_000_000, output)
            meshes.append(self.check(log.getvalue(), output, STAGES))
            self.assertNotIn("blue cup", log.getvalue())
        self.assertTrue((meshes[0].vertices == meshes[1].vertices).all())
        self.assertNotEqual(meshes[0].vertices.tobytes(), meshes[2].vertices.tobytes())
        export_mesh(*decoded, 200, output)
        self.assertLess(len(trimesh.load(output, force="mesh").faces), len(meshes[2].faces) / 2)

    @unittest.skipUnless(support.HAS_MLX, support.NEEDS_BOTH)
    def test_mlx_worker_process(self):
        output = Path(self.directory.name) / "mlx.glb"
        done = subprocess.run(
            [sys.executable, "-E", "-s", "-B", "-u", str(WORKER), "trellis-text-mlx", str(self.weights), "-",
             str(output), "7", "1000000"],
            input="blue cup".encode(), capture_output=True, timeout=300, cwd=self.directory.name)
        log = done.stdout.decode()
        self.assertEqual(done.returncode, 0, done.stderr.decode())
        self.check(log, output, [*STAGES, "mesh_export"])
        self.assertNotIn("blue cup", log + done.stderr.decode())


if __name__ == "__main__":
    unittest.main()
