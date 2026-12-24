import json
import weakref

import pytest
import torch

from pixalcuda.runtime import Runtime


def test_stages_are_reported_and_marked(tmp_path, capsys):
    runtime = Runtime(tmp_path / "new", "cpu", {"seed": 42})
    with runtime.stage("shape_lr"):
        pass
    assert "=== shape_lr ===" in capsys.readouterr().out.splitlines()
    report = json.loads((tmp_path / "new/report.json").read_text())
    assert report["schema"] == "pixalcuda.runtime.v1" and report["status"] == "running"
    stage, = report["stages"]
    assert stage["name"] == "shape_lr" and stage["status"] == "complete"
    assert stage["elapsed_seconds"] >= 0 and stage["peak_sampled_rss_bytes"] > 0


def test_failure_leaves_a_report(tmp_path):
    runtime = Runtime(tmp_path, "cpu", {"seed": 42})
    with pytest.raises(MemoryError), runtime.recording():
        with runtime.stage("shape_hr"):
            raise MemoryError("too many")
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "failed" and report["error"] == "MemoryError: too many"
    assert report["stages"][-1]["status"] == "failed"
    assert [path.name for path in tmp_path.iterdir()] == ["report.json"]


def test_a_model_is_dropped_after_its_callback(tmp_path):
    runtime = Runtime(tmp_path, "cpu", {})
    state = torch.nn.Linear(3, 2).state_dict()
    bias = state["bias"].clone()
    references = []

    def use(model):
        references.append(weakref.ref(model))
        return model(torch.zeros(1, 3))[0]

    torch.testing.assert_close(runtime.run_model(lambda: torch.nn.Linear(3, 2), state, use), bias)
    assert references[0]() is None
