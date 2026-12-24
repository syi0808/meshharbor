"""The stages and their data flow, with stand-ins for the neural models."""

import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from pixalcuda import pipeline as module
from pixalcuda.pipeline import Pipeline, dense_coordinates
from pixalcuda.runtime import Runtime

STAGES = ["preprocess_camera", "dino_features", "sparse_structure", "shape_lr", "coordinate_subdivision",
          "hr_conditioning", "shape_hr", "shape_decode", "texture_flow", "texture_decode", "pbr_export"]


class ControlledWeights:
    dinov3, naf = Path("dino"), Path("naf")

    def __init__(self, multiview=False, moge=None):
        self.multiview, self.moge = multiview, moge

    def checkpoint(self, name):
        return Path(name)

    def files(self):
        return {}

    def config(self):
        normalization = {"mean": [0.] * 32, "std": [1.] * 32}
        params = {"params": {"steps": 12, "guidance_strength": 7.5, "guidance_interval": [0.6, 1.0]}}
        return {"shape_slat_normalization": normalization, "tex_slat_normalization": normalization,
                "sparse_structure_sampler": params, "shape_slat_sampler": params, "tex_slat_sampler": params}


@pytest.fixture
def models(monkeypatch):
    """Replace every model. Returns what each one was asked for."""
    decoded = dense_coordinates(3, "cpu")
    calls = []

    def structure(latent):
        assert latent.dtype == torch.float16
        output = torch.full((1, 1, 64, 64, 64), -1.)
        output[:, :, 16:20, 16:20, 16:20] = 1
        return output

    def decode_shape(features, coordinates, coordinates_only=False):
        if coordinates_only:
            return torch.cat((coordinates[:, :1], coordinates[:, 1:] * 16), 1)
        output = torch.zeros((len(decoded), 7))
        output[:, 3:6] = 1
        return output, decoded, [torch.ones((len(coordinates), 8), dtype=torch.bool)]

    def decode_texture(features, coordinates, guides):
        assert guides[0].all() and len(guides[0]) == len(coordinates)
        return torch.zeros((len(decoded), 6)), decoded, guides

    stand_ins = {"dino": lambda image: torch.zeros((1, (image.shape[-1] // 16) ** 2 + 5, 1024)), "naf": None,
                 "structure_decoder": structure, "shape_decoder": decode_shape, "texture_decoder": decode_texture}

    def run_model(runtime, factory, path, callback, dtype=torch.float32, ignored=()):
        assert dtype == (torch.float16 if path.name == "structure_decoder" else torch.float32)
        calls.append(path.name)
        return callback(stand_ins.get(path.name))

    def sample_flow(model, noise, context, coordinates, params, concat=None, guidance_reuse=1):
        calls.append((params["steps"], params["guidance_interval"], guidance_reuse, tuple(context["proj"].shape), concat is not None))
        return torch.zeros_like(noise)

    def project(encoded, image, coordinates, resolution, *_inputs):
        calls.append(("project", image.shape[-1], resolution, _inputs[-1]))
        return {"global": encoded[:, :5], "proj": torch.zeros(1, len(coordinates), 1024 if resolution == 16 else 2048)}

    def project_views(encoded, views, coordinates, resolution, size, device, naf, target):
        return project(encoded[0], views.tensor(0, size, device), coordinates, resolution, naf, target)

    monkeypatch.setattr(Runtime, "run_model", run_model)
    monkeypatch.setattr(module, "sample_flow", sample_flow)
    monkeypatch.setattr(module, "build_conditioning", project)
    monkeypatch.setattr(module, "build_multiview_conditioning", project_views)
    return calls


@pytest.fixture
def images(tmp_path):
    paths = [tmp_path / f"{index}.png" for index in range(5)]
    for path in paths:
        Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(path)
    return paths


def cameras(count):
    return {"frames": [{"image_index": index, "azimuth_degrees": index * 72, "elevation_degrees": 0,
                        "distance": 3.119205, "fov_degrees": 20} for index in reversed(range(count))]}


def test_single_image(tmp_path, models, images, capsys):
    output = tmp_path / "run"
    pipeline = Pipeline(ControlledWeights(), "cpu", samplers={"shape_slat_sampler": {"steps": 5, "guidance_end": 0.9}}, guidance_reuse=2)
    assert pipeline.generate(output, images[0], texture_size=512, seed=7) == output / "result.glb"
    assert sorted(path.name for path in output.iterdir()) == ["report.json", "result.glb"]

    report = json.loads((output / "report.json").read_text())
    assert report["schema"] == "pixalcuda.runtime.v1" and report["status"] == "complete"
    assert report["validation"]["embedded_pbr"] and report["mesh_cleanup"]["after"]["nonmanifold_edges"] == 0
    assert set(report["mesh_process"]["elapsed_seconds"]) == {"mesh_extract", "mesh_cleanup", "uv_unwrap", "uv_rasterize"}
    assert report["mesh_process"]["waited_seconds"] >= 0 and report["mesh_process"]["peak_rss_bytes"] > 0
    assert [stage["name"] for stage in report["stages"]] == STAGES
    markers = [line for line in capsys.readouterr().out.splitlines() if line.startswith("===")]
    assert markers == [f"=== {name} ===" for name in STAGES]
    identity = report["identity"]
    assert identity["conditioning_mode"] == "single" and identity["camera"] == "fixed" and identity["fov_degrees"] == 49.13
    assert identity["guidance_reuse"] == 2 and identity["samplers"]["shape_slat_sampler"]["steps"] == 5
    assert "moge/model.py" in identity["source_files"]

    assert [call for call in models if call[0] == "project"] == [
        ("project", 512, 16, None), ("project", 512, 32, 512), ("project", 1024, 32, 512)]
    assert [call for call in models if call[0] in (5, 12)] == [
        (12, (0.6, 1.0), 2, (1, 4096, 1024), False), (5, (0.6, 0.9), 2, (1, 8, 2048), False),
        (5, (0.6, 0.9), 2, (1, 8, 2048), False), (12, (0.6, 1.0), 2, (1, 8, 2048), True)]


def test_posed_views_have_their_own_texture_conditioning(tmp_path, models, images):
    pipeline = Pipeline(ControlledWeights(multiview=True), "cpu")
    pipeline.generate(tmp_path / "run", images=images, camera_metadata=cameras(5), texture_size=512)
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert [stage["name"] for stage in report["stages"]] == [*STAGES[:6], "texture_conditioning", *STAGES[6:]]
    assert report["identity"]["conditioning_mode"] == "multiview_average" and report["identity"]["camera"] == "posed"
    assert len(report["identity"]["views"]["frames"]) == 5
    assert ("project", 1024, 32, 1024) in models


def test_moge_supplies_the_field_of_view(tmp_path, models, images, monkeypatch):
    seen = []
    monkeypatch.setattr("pixalcuda.moge.load_moge", lambda path, device: seen.append(path) or "model")
    monkeypatch.setattr("pixalcuda.moge.estimate_fov", lambda model, image: seen.append((model, image.shape)) or 31.5)
    monkeypatch.setattr(module, "camera_from_fov", lambda fov: seen.append(fov))
    pipeline = Pipeline(ControlledWeights(moge=Path("moge.pt")), "cpu")
    pipeline.generate(tmp_path / "run", images[0], texture_size=512)
    assert seen == [Path("moge.pt"), ("model", (1, 3, 512, 512)), 31.5]
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert report["identity"]["camera"] == "auto" and report["identity"]["fov_degrees"] is None
    assert report["estimated_fov_degrees"] == 31.5


def test_too_many_tokens_fail_with_a_report(tmp_path, models, images):
    pipeline = Pipeline(ControlledWeights(), "cpu", module.Limits(max_tokens=7))
    with pytest.raises(MemoryError, match="Active tokens=8, limit=7"):
        pipeline.generate(tmp_path / "run", images[0])
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert report["status"] == "failed" and report["stages"][-1]["name"] == "sparse_structure"


def test_a_failed_mesh_stops_the_run(tmp_path, models, images, monkeypatch):
    monkeypatch.setattr(module, "MeshOptions", lambda resolution, faces, texture: (resolution, faces, texture))
    with pytest.raises(RuntimeError, match="(?s)Mesh preparation failed.*Traceback"):
        Pipeline(ControlledWeights(), "cpu").generate(tmp_path / "run", images[0])
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert report["status"] == "failed" and not (tmp_path / "run/result.glb").exists()


@pytest.mark.parametrize("weights,inputs", [
    ({}, {}),
    ({}, {"image_path": "a.png", "images": ["b.png"], "camera_metadata": {}}),
    ({}, {"image_path": "a.png", "camera_metadata": {}}),
    ({"multiview": True}, {"images": ["b.png"]}),
    ({"multiview": True}, {"image_path": "a.png"}),
    ({}, {"images": ["b.png"], "camera_metadata": {}}),
    ({"multiview": True}, {"images": ["b.png"], "camera_metadata": {}, "fov_degrees": 30}),
    ({"moge": Path("moge.pt")}, {"image_path": "a.png", "fov_degrees": 30}),
])
def test_contradicting_inputs_fail_before_anything_is_written(tmp_path, weights, inputs):
    with pytest.raises(ValueError):
        Pipeline(ControlledWeights(**weights), "cpu").generate(tmp_path / "run", **inputs)
    assert not (tmp_path / "run").exists()
