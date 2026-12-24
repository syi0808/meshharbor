import json

import pytest

import worker
from pixalcuda.limits import Limits

WEIGHTS = ["--model-dir", "models", "--dinov3", "dino", "--naf", "naf.pth"]
SINGLE = ["--image", "in.png", "--output-dir", "out", *WEIGHTS]


@pytest.fixture
def transforms(tmp_path):
    path = tmp_path / "cameras.json"
    path.write_text('{"frames": []}')
    return str(path)


@pytest.fixture
def run(monkeypatch):
    """Run the worker with a pipeline that only records its inputs."""
    calls = {}

    class Recorder:
        def __init__(self, weights, *settings):
            calls.update(weights=weights, settings=settings)

        def generate(self, *inputs, **options):
            calls.update(inputs=inputs, options=options)
            return "out/result.glb"

    monkeypatch.setattr("pixalcuda.pipeline.Pipeline", Recorder)
    monkeypatch.setattr("pixalcuda.weights.Weights.locate", lambda *paths, **options: (paths, options))
    return lambda *arguments: (worker.main(list(arguments)), calls)[1]


def test_defaults(run, capsys):
    calls = run(*SINGLE)
    assert calls["weights"] == (("models", "dino", "naf.pth", None), {"multiview": False})
    assert calls["settings"] == ("cuda", Limits(), {}, 1)
    assert calls["inputs"] == ("out", "in.png")
    assert calls["options"] == {"images": None, "camera_metadata": None, "seed": 42, "texture_size": 1024,
                                "target_faces": 100000, "fov_degrees": None}
    assert capsys.readouterr().out == "Saved PBR GLB: out/result.glb\n"


def test_every_option_arrives(run, transforms):
    samplers = {"tex_slat_sampler": {"steps": 20}}
    calls = run(*SINGLE, "--moge", "moge.pt", "--samplers", json.dumps(samplers), "--guidance-reuse", "2", "--device", "cpu",
                "--seed", "7", "--texture-size", "2048", "--target-faces", "5000", "--max-tokens", "9", "--conditioning-cache-mb", "0")
    assert calls["weights"][0] == ("models", "dino", "naf.pth", "moge.pt")
    assert calls["settings"] == ("cpu", Limits(max_tokens=9, conditioning_cache_mb=0), samplers, 2)
    assert (calls["options"]["seed"], calls["options"]["texture_size"], calls["options"]["target_faces"]) == (7, 2048, 5000)
    assert run(*SINGLE, "--fov-degrees", "35.5")["options"]["fov_degrees"] == 35.5
    calls = run("--images", "a.png", "b.png", "--transforms", transforms, "--output-dir", "out", *WEIGHTS)
    assert calls["weights"][1] == {"multiview": True} and calls["inputs"] == ("out", None)
    assert calls["options"]["images"] == ["a.png", "b.png"] and calls["options"]["camera_metadata"] == {"frames": []}


@pytest.mark.parametrize("arguments,message", [
    (["--fov-degrees", "20", "--moge", "moge.pt"], "not both"),
    (["--fov-degrees", "200"], "between 1 and 150"),
    (["--fov-degrees", "nan"], "between 1 and 150"),
    (["--transforms", "cameras.json"], "supplied together"),
    (["--images", "a.png"], "not allowed with"),
    (["--samplers", "{"], "--samplers"),
    (["--samplers", '{"tex_slat_sampler": {"cfg": 1}}'], "Unknown sampler setting: tex_slat_sampler.cfg"),
    (["--guidance-reuse", "0"], "must be positive"),
    (["--target-faces", "3"], "at least 4"),
    (["--texture-size", "4096"], "invalid choice"),
    (["--max-voxels", "0"], "must be positive"),
    (["--camera", "fixed"], "unrecognized"),
    (["--no-rembg"], "unrecognized"),
    (["generate"], "unrecognized"),
])
def test_invalid_options_stop_before_torch_is_needed(arguments, message, capsys):
    with pytest.raises(SystemExit) as error:
        worker.parse_args([*SINGLE, *arguments])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--fov-degrees", "20"], ["--moge", "moge.pt"]])
def test_posed_views_refuse_another_field_of_view(arguments, transforms, capsys):
    with pytest.raises(SystemExit):
        worker.parse_args(["--images", "a.png", "--transforms", transforms, "--output-dir", "out", *WEIGHTS, *arguments])
    assert "Posed cameras" in capsys.readouterr().err


def test_unreadable_camera_file_is_named(tmp_path, capsys):
    (tmp_path / "bad.json").write_text("{")
    for name in ("bad.json", "missing.json"):
        with pytest.raises(SystemExit):
            worker.parse_args(["--images", "a.png", "--transforms", str(tmp_path / name), "--output-dir", "out", *WEIGHTS])
        assert "--transforms: " in capsys.readouterr().err
