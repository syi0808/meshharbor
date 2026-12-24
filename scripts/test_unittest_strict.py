import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RUNNER = Path(__file__).with_name("unittest_strict.py")


class StrictRunnerTests(unittest.TestCase):
    def run_suite(self, body, *arguments):
        with tempfile.TemporaryDirectory() as directory:
            if body is not None:
                source = f"import unittest\n\nclass Sample(unittest.TestCase):\n    def test_one(self):\n        {body}\n"
                Path(directory, "test_sample.py").write_text(source, encoding="utf-8")
            return subprocess.run([sys.executable, "-B", str(RUNNER), "-s", directory, *arguments],
                                  capture_output=True, text=True, timeout=60)

    def test_only_listed_skips_and_passing_tests_succeed(self):
        skip = 'self.skipTest("no Metal device")'
        for body, arguments, status, message in (
            ("pass", (), 0, "OK"),
            ("self.fail()", (), 1, "FAILED"),
            (skip, (), 1, "unexpected skip"),
            (skip, ("--allow-skip", "no Metal"), 1, "unexpected skip"),
            (skip, ("--allow-skip", "no Metal device"), 0, "OK (skipped=1)"),
            (None, (), 1, "no tests matched"),
        ):
            with self.subTest(body=body, arguments=arguments):
                result = self.run_suite(body, *arguments)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
