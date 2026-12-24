import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import check

ROOT = Path(__file__).resolve().parents[1]


def test_every_direct_dependency_is_imported():
    names = re.findall(r"^[a-z][\w-]*", (ROOT / "requirements/pixal3d-cuda.in").read_text(), re.MULTILINE)
    assert "torch" in names and "xatlas" in names
    modules = [{"pillow": "PIL"}.get(name, name.replace("-", "_")) for name in names]
    code = f"import check, sys; check.import_everything(); print([name for name in {modules} if name not in sys.modules])"
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout == "[]\n"


def test_output_is_one_line_of_json_and_one_line_about_the_problem(tmp_path):
    result = subprocess.run([sys.executable, "-E", "-s", "-B", "-u", ROOT / "check.py", "pixal3d-cuda"],
                            cwd=tmp_path, capture_output=True, text=True, check=False)
    report, = map(json.loads, result.stdout.splitlines())
    assert {"torch", "cuda_available", "cuda_runtime", "system_ram_gib", "available_ram_gib"} <= set(report)
    if not report["cuda_available"]:
        assert result.returncode == 1 and len(result.stderr.splitlines()) == 1
    assert not list(tmp_path.iterdir())


@pytest.fixture
def gpu(monkeypatch):
    """Pretend that the right PyTorch build and a GPU are here. Attention runs on the CPU."""
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu128")
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Test GPU")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=16 * 1024 ** 3))
    attention = check.attention_is_finite
    monkeypatch.setattr(check, "attention_is_finite", lambda dtype, device: attention(dtype, "cpu"))
    return monkeypatch


def failure(capsys):
    with pytest.raises(SystemExit) as error:
        check.main(["pixal3d-cuda"])
    assert "\n" not in error.value.code
    return capsys.readouterr().out, error.value.code


def test_a_usable_gpu_passes(gpu, capsys):
    check.main(["pixal3d-cuda"])
    report = json.loads(capsys.readouterr().out)
    assert report["sdpa_torch.float16"] is report["sdpa_torch.float32"] is True
    assert (report["gpu"], report["capability"], report["vram_gib"]) == ("Test GPU", [8, 6], 16)


@pytest.mark.parametrize("version,cuda,found", [
    ("2.10.0+cu128", "12.8", "2.10.0+cu128 for CUDA 12.8"), ("2.11.0", "13.0", "2.11.0 for CUDA 13.0"),
    ("2.11.0+cpu", None, "2.11.0+cpu for the CPU")])
def test_another_pytorch_build_is_named(gpu, capsys, version, cuda, found):
    gpu.setattr(torch, "__version__", version)
    gpu.setattr(torch.version, "cuda", cuda)
    out, message = failure(capsys)
    assert json.loads(out)["torch"] == version and found in message


def test_a_missing_gpu_and_the_warning_of_pytorch_are_reported(gpu, capsys):
    def unavailable():
        import warnings
        warnings.warn("The NVIDIA driver on your system is too old\nPlease update", stacklevel=1)
        return False

    gpu.setattr(torch.cuda, "is_available", unavailable)
    out, message = failure(capsys)
    assert json.loads(out)["cuda_available"] is False
    assert message == "PyTorch finds no usable NVIDIA GPU: The NVIDIA driver on your system is too old"


def test_attention_that_is_not_finite_or_fails_is_reported(gpu, capsys):
    gpu.setattr(check, "attention_is_finite", lambda dtype, device: dtype != torch.float16)
    out, message = failure(capsys)
    assert json.loads(out)["sdpa_torch.float16"] is False and "torch.float16" in message and "Test GPU" in message

    def broken(dtype, device):
        raise RuntimeError("CUDA error: no kernel image is available\nCompile with ...")

    gpu.setattr(check, "attention_is_finite", broken)
    assert failure(capsys) == ("", "The GPU cannot run the attention check: CUDA error: no kernel image is available")


def test_a_missing_package_is_named(gpu, capsys):
    gpu.setitem(sys.modules, "xatlas", None)
    assert "xatlas" in failure(capsys)[1]
