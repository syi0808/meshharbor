"""The check after an installation."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import check
from triposg.backends.torch_ops import TorchOps


class CheckTest(unittest.TestCase):
    def run_check(self, *arguments):
        with tempfile.TemporaryDirectory() as folder:
            return subprocess.run(
                [sys.executable, "-E", "-s", "-B", "-u", str(ROOT / "check.py"), *arguments],
                cwd=folder, capture_output=True, text=True,
            )

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "needs MLX")
    def test_mlx(self):
        result = self.run_check("triposg-mlx")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(result.stdout.count("\n"), 1)
        self.assertEqual(json.loads(result.stdout)["backend"], "triposg-mlx")

    @unittest.skipIf(torch.cuda.is_available(), "this machine has a GPU")
    def test_a_missing_gpu_gives_one_line(self):
        result = self.run_check("triposg-cuda")
        self.assertEqual((result.returncode, result.stdout), (1, ""))
        self.assertRegex(result.stderr, "^triposg-cuda cannot run here: .*GPU.*\n$")

    def test_an_unknown_backend_is_refused(self):
        self.assertNotEqual(self.run_check("other").returncode, 0)

    def test_attention_on_the_cpu(self):
        check.check_attention(TorchOps("cpu"))


if __name__ == "__main__":
    unittest.main()
