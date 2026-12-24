#!/usr/bin/env python3
"""Check the QuadriFlow candidate a QA workflow was dispatched with, before using it.

The run, artifact and digests come from workflow_dispatch inputs through the
environment. Every value must have its exact form, and GitHub's own metadata must
tie the artifact to a completed candidate build of that commit on main.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Mapping

SHA1 = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
POSITIVE = re.compile(r"[1-9][0-9]{0,18}")
REPOSITORY = re.compile(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+")
WORKFLOW_PATH = ".github/workflows/quadriflow-candidate-build.yml"
MAX_ARCHIVE_BYTES = 160 * 1024 * 1024
REQUIRED = {
    "MESHHARBOR_CANDIDATE_RUN_ID": POSITIVE,
    "MESHHARBOR_CANDIDATE_RUN_ATTEMPT": POSITIVE,
    "MESHHARBOR_CANDIDATE_SOURCE_COMMIT": SHA1,
    "MESHHARBOR_CANDIDATE_ARTIFACT_ID": POSITIVE,
    "MESHHARBOR_CANDIDATE_ARTIFACT_SHA256": SHA256,
    "GITHUB_REPOSITORY": REPOSITORY,
}
# Used by one workflow each. Checked whenever that workflow sets them.
OPTIONAL = {
    "MESHHARBOR_EXPECTED_OUTPUT_SHA256": SHA256,
    "MESHHARBOR_EXPECTED_ARCHIVE_SHA256": SHA256,
}


class CandidateInputError(ValueError):
    """Raised when an input is malformed or does not match GitHub's metadata."""


def read_inputs(environment: Mapping[str, str]) -> dict[str, str]:
    values = {}
    for name, pattern in {**REQUIRED, **OPTIONAL}.items():
        if name in OPTIONAL and name not in environment:
            continue
        value = environment.get(name, "")
        if not pattern.fullmatch(value):
            raise CandidateInputError(f"{name} is missing or malformed")
        values[name] = value
    return values


def check_metadata(values: Mapping[str, str], artifact_name: str, run: Any, artifact: Any) -> None:
    if not isinstance(run, dict) or not isinstance(artifact, dict):
        raise CandidateInputError("GitHub returned unexpected run or artifact metadata")
    run_id = int(values["MESHHARBOR_CANDIDATE_RUN_ID"])
    commit = values["MESHHARBOR_CANDIDATE_SOURCE_COMMIT"]
    expected_run = {
        "id": run_id,
        "run_attempt": int(values["MESHHARBOR_CANDIDATE_RUN_ATTEMPT"]),
        "head_sha": commit,
        "head_branch": "main",
        "event": "workflow_dispatch",
        "path": WORKFLOW_PATH,
        "status": "completed",
    }
    for key, expected in expected_run.items():
        if run.get(key) != expected:
            raise CandidateInputError(f"candidate run {key} does not match")
    # A later native job can fail after the signed artifact was verified.
    if run.get("conclusion") not in ("success", "failure"):
        raise CandidateInputError("candidate run was cancelled or did not finish")

    expected_artifact = {
        "id": int(values["MESHHARBOR_CANDIDATE_ARTIFACT_ID"]),
        "name": artifact_name,
        "digest": "sha256:" + values["MESHHARBOR_CANDIDATE_ARTIFACT_SHA256"],
        "expired": False,
    }
    for key, expected in expected_artifact.items():
        if artifact.get(key) != expected:
            raise CandidateInputError(f"candidate artifact {key} does not match")
    size = artifact.get("size_in_bytes")
    if type(size) is not int or not 0 < size <= MAX_ARCHIVE_BYTES:
        raise CandidateInputError("candidate artifact size is invalid or exceeds the limit")
    origin = artifact.get("workflow_run")
    if not isinstance(origin, dict) or (
        origin.get("id"), origin.get("head_sha"), origin.get("head_branch")
    ) != (run_id, commit, "main"):
        raise CandidateInputError("candidate artifact did not come from the candidate run")


def _gh_api(endpoint: str, **options: Any) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["gh", "api", "--method", "GET", endpoint], check=True, timeout=120, **options
    )


def check_candidate(
    environment: Mapping[str, str],
    artifact_name: str,
    download: Path | None = None,
    api: Callable[..., subprocess.CompletedProcess[bytes]] = _gh_api,
) -> None:
    values = read_inputs(environment)
    actions = f"repos/{values['GITHUB_REPOSITORY']}/actions"
    artifact_endpoint = f"{actions}/artifacts/{values['MESHHARBOR_CANDIDATE_ARTIFACT_ID']}"
    run, artifact = (
        json.loads(api(endpoint, stdout=subprocess.PIPE).stdout)
        for endpoint in (f"{actions}/runs/{values['MESHHARBOR_CANDIDATE_RUN_ID']}", artifact_endpoint)
    )
    check_metadata(values, artifact_name, run, artifact)
    if download is not None:
        # gh follows the API's redirect to the ZIP. The consumer checks its digest.
        with download.open("xb") as destination:
            api(f"{artifact_endpoint}/zip", stdout=destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-name", required=True, help="exact name of the candidate artifact")
    parser.add_argument("--download", type=Path, help="also save the artifact ZIP to this new file")
    args = parser.parse_args(argv)
    try:
        check_candidate(os.environ, args.artifact_name, args.download)
    except (CandidateInputError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"candidate check failed: {error}", file=sys.stderr)
        return 1
    print("The candidate inputs match GitHub's run and artifact metadata.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
