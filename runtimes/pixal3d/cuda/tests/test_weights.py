import pytest
from safetensors.torch import save_file
import torch

from pixalcuda import weights
from pixalcuda.weights import CHECKPOINTS, Weights, load_model


def linear(inputs=3):
    return torch.nn.Linear(inputs, 2)


def test_strict_streaming_loader_materializes_meta_and_casts(tmp_path):
    expected = linear().half()
    checkpoint = tmp_path / "weights.safetensors"
    save_file(expected.state_dict(), checkpoint)
    actual = load_model(linear, checkpoint, "cpu", torch.float32)
    torch.testing.assert_close(actual.weight, expected.weight.float())
    assert not any(parameter.is_meta or parameter.requires_grad for parameter in actual.parameters())
    with pytest.raises(ValueError, match="shape"):
        load_model(lambda: linear(4), checkpoint, "cpu", torch.float32)
    with pytest.raises(ValueError, match="mismatch"):
        load_model(lambda: torch.nn.Sequential(linear()), checkpoint, "cpu", torch.float32)


def test_only_named_tensors_may_be_left_over():
    state = {**linear().state_dict(), "extra": torch.ones(1)}
    with pytest.raises(ValueError, match="unexpected=.*extra"):
        load_model(linear, dict(state), "cpu", torch.float32)
    load_model(linear, dict(state), "cpu", torch.float32, ignored=("extra",))
    del state["bias"]
    with pytest.raises(ValueError, match="missing=.*bias"):
        load_model(linear, state, "cpu", torch.float32, ignored=("extra", "bias"))


def test_loader_rejects_overflowing_fp16_conversion():
    model = linear()
    with torch.no_grad():
        model.weight.fill_(70000)
    with pytest.raises(FloatingPointError, match="wider dtype"):
        load_model(linear, model.state_dict(), "cpu", torch.float16)
    assert load_model(linear, model.state_dict(), "cpu", torch.float32).weight.isfinite().all()


def test_pytorch_checkpoints_cannot_run_code(tmp_path):
    class Payload:
        def __reduce__(self):
            return print, ("unpickled",)

    torch.save(linear().state_dict(), tmp_path / "good.pth")
    load_model(linear, tmp_path / "good.pth", "cpu", torch.float32)
    torch.save({"weight": Payload()}, tmp_path / "bad.pth")
    with pytest.raises(Exception, match="[Ww]eights.only"):
        load_model(linear, tmp_path / "bad.pth", "cpu", torch.float32)


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Empty files where each model belongs."""
    (tmp_path / "ckpts").mkdir()
    for name in CHECKPOINTS.values():
        (tmp_path / "ckpts" / f"{name}.safetensors").touch()
    for name in ("pipeline.json", "model.safetensors", "naf.pth", "moge.pt"):
        (tmp_path / name).touch()
    monkeypatch.setattr(weights, "NAF_SHA256", weights.sha256_file(tmp_path / "naf.pth"))
    return tmp_path


def test_dinov3_is_a_file_or_its_snapshot(files):
    located = Weights.locate(files, files, files / "naf.pth")
    assert located.dinov3 == files / "model.safetensors"
    assert located == Weights.locate(str(files), str(files / "model.safetensors"), str(files / "naf.pth"))
    assert set(located.files()) == {*CHECKPOINTS, "dinov3", "naf"}
    assert Weights.locate(files, files, files / "naf.pth", files / "moge.pt").files()["moge"] == files / "moge.pt"


def test_every_missing_file_is_named_before_a_model_is_loaded(files):
    (files / "pipeline.json").unlink()
    with pytest.raises(FileNotFoundError, match="pipeline.json.*other.pt"):
        Weights.locate(files, files, files / "naf.pth", files / "other.pt")


def test_an_unexpected_naf_checkpoint_is_rejected(files):
    (files / "naf.pth").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        Weights.locate(files, files, files / "naf.pth")


def test_posed_views_never_use_single_view_flows(files):
    with pytest.raises(FileNotFoundError, match="pipeline_mv.json.*_mv.safetensors"):
        Weights.locate(files, files, files / "naf.pth", multiview=True)
    posed = Weights(files, files, files, multiview=True)
    names = {name: posed.checkpoint(name).stem for name in CHECKPOINTS}
    assert {name for name in names if names[name].endswith("_mv")} == {"structure", "shape_lr", "shape_hr", "texture"}
