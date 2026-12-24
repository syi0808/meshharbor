import contextlib
import io
import json
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import support
import check
from lato2 import backends


class CheckTests(unittest.TestCase):
    def test_wrong_arguments_exit_with_the_usage(self):
        for arguments in ([], ["mlx"]):
            with patch.object(sys, "argv", ["check.py", *arguments]), self.assertRaisesRegex(SystemExit, "usage"):
                check.main()

    @unittest.skipUnless(support.HAS_MLX, support.NEEDS_MLX)
    def test_mlx_installation(self):
        done = subprocess.run([sys.executable, "-E", "-s", "-B", str(support.RUNTIME / "check.py"), "lato2-mlx"],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        line, = done.stdout.splitlines()
        self.assertEqual({key: json.loads(line)[key] for key in ("backend", "python")},
                         {"backend": "lato2-mlx", "python": sys.version.split()[0]})

    def test_cuda_installation_with_the_cpu_in_its_place(self):
        def run(backend):
            with patch.object(sys, "argv", ["check.py", "lato2-cuda"]), \
                    patch.object(backends, "create", return_value=backend), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                check.main()
            return json.loads(output.getvalue())

        self.assertIn("torchvision", run(backends.TorchBackend("cpu")))
        broken = backends.TorchBackend("cpu")
        broken.place = lambda model: lambda x, *others: x if others else SimpleNamespace(feats=x.feats[:, :1] * 0)
        with self.assertRaisesRegex(SystemExit, "wrong results"):
            run(broken)
        broken.place = Mock(side_effect=OSError("one\n  two"))
        with self.assertRaisesRegex(SystemExit, "^lato2-cuda cannot run here: OSError: one two$"):
            run(broken)


if __name__ == "__main__":
    unittest.main()
