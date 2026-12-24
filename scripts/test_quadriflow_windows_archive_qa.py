import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import quadriflow_windows_archive_qa as qa


def zip_bytes(members):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
    return stream.getvalue()


def tar_bytes(members):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, raw in members.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            archive.addfile(entry, io.BytesIO(raw))
    return stream.getvalue()


class WindowsArchiveInputTests(unittest.TestCase):
    def test_pinned_bytes_are_required_and_never_replaced(self):
        payload = b"a small reviewed file\n"
        pin = len(payload), hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "public-notice.txt"
            path.write_bytes(payload)
            self.assertEqual(qa.read_input("boost", path, *pin), payload)
            path.write_bytes(payload.lower().replace(b"small", b"smell"))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                qa.read_input("boost", path, *pin)
            path.write_bytes(payload + b"x")
            with self.assertRaisesRegex(ValueError, "invalid boost input"):
                qa.read_input("boost", path, *pin)

    def test_candidate_arguments_must_have_their_exact_form(self):
        for parse, good, bad in (
            (qa.sha256_argument, "a" * 64, ("A" * 64, "a" * 63, f"{'a' * 64}\n")),
            (qa.commit_argument, "a" * 40, ("main", "a" * 64)),
            (qa.positive_argument, "501", ("0", "-1", "5e2")),
        ):
            self.assertEqual(str(parse(good)), good)
            for value in bad:
                with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                    parse(value)

    def test_dispatched_candidate_reaches_the_manifest_only_with_the_reviewed_archive(self):
        files = {
            "candidate": zip_bytes({
                "third-party-notices/LICENSE.txt": b"QuadriFlow notice\n",
                "third-party-notices/3rd/lemon-1.3.1/LICENSE": b"LEMON notice\n",
                "third-party-notices/3rd/MapleCOMSPS_LRB/LICENSE": b"Maple notice\n",
                "quadriflow.exe": b"MZ stand-in", "provenance.json": b"{}\n", "provenance.sigstore.json": b"{}\n",
            }),
            "eigen": tar_bytes({f"eigen-5.0.1/{name}": f"{name}\n".encode() for name in qa.COPYING}),
            "boost": b"Boost notice\n", "pcg": b"/*\n * PCG notice\n */\n#pragma once\n", "apache": b"Apache notice\n",
        }
        pins = {name: (len(raw), hashlib.sha256(raw).hexdigest()) for name, raw in files.items()}
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for name, raw in files.items():
                (root / name).write_bytes(raw)

            def run(output, digest):
                arguments = [part for name in files for part in (f"--{name}", str(root / name))]
                arguments += ["--output", str(root / output), "--candidate-sha256", pins["candidate"][1],
                              "--workflow-commit", "ab" * 20, "--workflow-run-id", "501",
                              "--workflow-run-attempt", "2", "--expected-archive-sha256", digest]
                upstream = {name: pin for name, pin in pins.items() if name != "candidate"}
                with (patch.object(qa, "UPSTREAM_PINS", upstream), patch.object(sys, "argv", ["qa", *arguments]),
                      redirect_stdout(io.StringIO())):
                    qa.main()

            # The first rehearsal reports the digest to review, and writes no manifest.
            with self.assertRaisesRegex(ValueError, "not the reviewed digest") as failure:
                run("first", "0" * 64)
            archive = (root / "first/windows-rehearsal.tar").read_bytes()
            digest = hashlib.sha256(archive).hexdigest()
            self.assertIn(digest, str(failure.exception))
            self.assertFalse((root / "first/local-only-manifest.json").exists())

            run("second", digest)
            manifest = qa.json.loads((root / "second/local-only-manifest.json").read_bytes())
            self.assertEqual(manifest["artifacts"][0]["archive"]["sha256"], digest)
            self.assertEqual(manifest["artifacts"][0]["workflow"], {
                "repository": "syi0808/meshharbor", "path": ".github/workflows/quadriflow-candidate-build.yml",
                "run_id": 501, "run_attempt": 2, "commit": "ab" * 20,
            })

    def test_candidate_arguments_have_no_default(self):
        with patch.object(sys, "argv", ["qa"]), redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit):
            qa.main()
        for name in ("candidate-sha256", "workflow-commit", "workflow-run-id", "expected-archive-sha256"):
            self.assertIn(f"--{name}", log.getvalue())


if __name__ == "__main__":
    unittest.main()
