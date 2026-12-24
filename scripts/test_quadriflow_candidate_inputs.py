import copy
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import quadriflow_candidate_inputs as candidate

COMMIT = "ab" * 20
DIGEST = "cd" * 32
NAME = "quadriflow-signed-windows-x86_64"
ENVIRONMENT = {
    "GITHUB_REPOSITORY": "syi0808/meshharbor",
    "MESHHARBOR_CANDIDATE_RUN_ID": "501",
    "MESHHARBOR_CANDIDATE_RUN_ATTEMPT": "2",
    "MESHHARBOR_CANDIDATE_SOURCE_COMMIT": COMMIT,
    "MESHHARBOR_CANDIDATE_ARTIFACT_ID": "77",
    "MESHHARBOR_CANDIDATE_ARTIFACT_SHA256": DIGEST,
}
RUN = {
    "id": 501, "run_attempt": 2, "head_sha": COMMIT, "head_branch": "main", "event": "workflow_dispatch",
    "path": ".github/workflows/quadriflow-candidate-build.yml", "status": "completed", "conclusion": "success",
}
ARTIFACT = {
    "id": 77, "name": NAME, "digest": f"sha256:{DIGEST}", "expired": False, "size_in_bytes": 1_120_743,
    "workflow_run": {"id": 501, "head_sha": COMMIT, "head_branch": "main"},
}


class CandidateInputTests(unittest.TestCase):
    def test_every_input_is_required_in_its_exact_form(self):
        self.assertEqual(candidate.read_inputs(ENVIRONMENT), ENVIRONMENT)
        malformed = {
            "MESHHARBOR_CANDIDATE_RUN_ID": ("0", "-1", "501/../77", "501\n", "٥٠١"),
            "MESHHARBOR_CANDIDATE_RUN_ATTEMPT": ("0", "one"),
            "MESHHARBOR_CANDIDATE_SOURCE_COMMIT": ("main", COMMIT[:12], COMMIT.upper()),
            "MESHHARBOR_CANDIDATE_ARTIFACT_ID": ("77?x=1", " 77"),
            "MESHHARBOR_CANDIDATE_ARTIFACT_SHA256": (f"sha256:{DIGEST}", DIGEST[:-1], f"{DIGEST}\n"),
            "GITHUB_REPOSITORY": ("syi0808", "syi0808/meshharbor/x"),
            "MESHHARBOR_EXPECTED_OUTPUT_SHA256": ("$(id)",),
            "MESHHARBOR_EXPECTED_ARCHIVE_SHA256": ("0" * 63,),
        }
        self.assertEqual(set(malformed), {*candidate.REQUIRED, *candidate.OPTIONAL})
        for name, values in malformed.items():
            for value in ("", *values):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(candidate.CandidateInputError, name):
                        candidate.read_inputs({**ENVIRONMENT, name: value})

    def test_metadata_must_tie_the_artifact_to_the_candidate_run(self):
        for conclusion in ("success", "failure"):
            candidate.check_metadata(ENVIRONMENT, NAME, {**RUN, "conclusion": conclusion}, ARTIFACT)
        for target, key, value in (
            ("run", "id", 502), ("run", "run_attempt", 1), ("run", "head_sha", "0" * 40),
            ("run", "head_branch", "topic"), ("run", "event", "pull_request"), ("run", "path", "other.yml"),
            ("run", "status", "in_progress"), ("run", "conclusion", "cancelled"),
            ("artifact", "id", 78), ("artifact", "name", "other"), ("artifact", "expired", True),
            ("artifact", "digest", None), ("artifact", "size_in_bytes", 0),
            ("artifact", "size_in_bytes", candidate.MAX_ARCHIVE_BYTES + 1), ("artifact", "workflow_run", None),
            ("artifact", "workflow_run", {**ARTIFACT["workflow_run"], "id": 502}),
            ("artifact", "workflow_run", {**ARTIFACT["workflow_run"], "head_branch": "topic"}),
        ):
            metadata = {"run": copy.deepcopy(RUN), "artifact": copy.deepcopy(ARTIFACT)}
            metadata[target][key] = value
            with self.subTest(target=target, key=key, value=value):
                with self.assertRaises(candidate.CandidateInputError):
                    candidate.check_metadata(ENVIRONMENT, NAME, **metadata)

    def test_download_follows_the_checks_and_never_replaces_a_file(self):
        calls = []
        artifact = dict(ARTIFACT)

        def api(endpoint, stdout):
            calls.append(endpoint.removeprefix("repos/syi0808/meshharbor/actions/"))
            if stdout is not subprocess.PIPE:
                stdout.write(b"zip bytes")
                return subprocess.CompletedProcess([], 0)
            body = RUN if "/runs/" in endpoint else artifact
            return subprocess.CompletedProcess([], 0, json.dumps(body).encode())

        with TemporaryDirectory() as directory:
            target = Path(directory) / "candidate.zip"
            candidate.check_candidate(ENVIRONMENT, NAME, target, api)
            self.assertEqual(target.read_bytes(), b"zip bytes")
            self.assertEqual(calls, ["runs/501", "artifacts/77", "artifacts/77/zip"])
            with self.assertRaises(FileExistsError):
                candidate.check_candidate(ENVIRONMENT, NAME, target, api)
            calls.clear()
            artifact["expired"] = True
            with self.assertRaisesRegex(candidate.CandidateInputError, "expired"):
                candidate.check_candidate(ENVIRONMENT, NAME, Path(directory) / "late.zip", api)
            self.assertEqual(calls, ["runs/501", "artifacts/77"])

    def test_malformed_inputs_fail_before_any_request(self):
        log = io.StringIO()
        with (patch.dict(os.environ, {**ENVIRONMENT, "MESHHARBOR_CANDIDATE_RUN_ID": "1; id"}),
              patch.object(subprocess, "run") as run, redirect_stderr(log)):
            self.assertEqual(candidate.main(["--artifact-name", NAME]), 1)
        run.assert_not_called()
        self.assertIn("MESHHARBOR_CANDIDATE_RUN_ID is missing or malformed", log.getvalue())


if __name__ == "__main__":
    unittest.main()
