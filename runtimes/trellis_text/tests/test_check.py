import contextlib
import io
import json
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import support
import check


class CheckTests(unittest.TestCase):
    def test_wrong_arguments_exit_with_the_usage(self):
        for arguments in ([], ["trellis2-mlx"]):
            with patch.object(sys, "argv", ["check.py", *arguments]), self.assertRaisesRegex(SystemExit, "usage"):
                check.main()

    @unittest.skipUnless(support.HAS_MLX, support.NEEDS_MLX)
    def test_mlx_installation(self):
        done = subprocess.run([sys.executable, "-E", "-s", "-B", str(support.RUNTIME / "check.py"),
                               "trellis-text-mlx"], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        line, = done.stdout.splitlines()
        self.assertEqual({key: json.loads(line)[key] for key in ("backend", "python")},
                         {"backend": "trellis-text-mlx", "python": sys.version.split()[0]})

    @unittest.skipUnless(support.HAS_TORCH, support.NEEDS_TORCH)
    def test_cuda_installation_with_the_cpu_in_its_place(self):
        def run(function):
            with patch.object(sys, "argv", ["check.py", "trellis-text-cuda"]), \
                    patch.dict(check.CHECKS, {"trellis-text-cuda": function}), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                check.main()
            return json.loads(output.getvalue())

        self.assertIn("torch", run(lambda cells: check.check_cuda(cells, "cpu")))
        # A device that computes nonsense, and an error with several lines.
        with self.assertRaisesRegex(SystemExit, "wrong results"):
            run(lambda cells: (check.check_cuda(cells, "cpu")[0] * 0, ()))
        with self.assertRaisesRegex(SystemExit, "^trellis-text-cuda cannot run here: OSError: one two$"):
            run(Mock(side_effect=OSError("one\n  two")))


if __name__ == "__main__":
    unittest.main()
