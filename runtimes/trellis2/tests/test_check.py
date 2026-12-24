"""The check after an installation."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import check

HAS_MLX = importlib.util.find_spec("mlx") is not None


class CheckTest(unittest.TestCase):
    def run_check(self, *arguments):
        with tempfile.TemporaryDirectory() as folder:
            return subprocess.run(
                [sys.executable, "-E", "-s", "-B", "-u", str(ROOT / "check.py"), *arguments],
                cwd=folder, capture_output=True, text=True,
            )

    @unittest.skipUnless(HAS_MLX and torch.backends.mps.is_available(), "needs MLX")
    def test_mlx(self):
        result = self.run_check("trellis2-mlx")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(result.stdout.count("\n"), 1)
        self.assertEqual(json.loads(result.stdout)["backend"], "trellis2-mlx")

    @unittest.skipIf(torch.cuda.is_available(), "this machine has a GPU")
    def test_a_missing_gpu_gives_one_line(self):
        result = self.run_check("trellis2-cuda")
        self.assertEqual((result.returncode, result.stdout), (1, ""))
        self.assertRegex(result.stderr, "^trellis2-cuda cannot run here: .*GPU.*\n$")

    def test_an_unknown_backend_is_refused(self):
        self.assertNotEqual(self.run_check("other").returncode, 0)

    @unittest.skipUnless(importlib.util.find_spec("fast_simplification"), "needs the stand-in")
    def test_cuda_path_on_the_cpu(self):
        import fake_cumesh

        with patch.dict(sys.modules, cumesh=fake_cumesh):
            self.assertIn("cumesh", check.check_cuda("cpu"))


if __name__ == "__main__":
    unittest.main()
