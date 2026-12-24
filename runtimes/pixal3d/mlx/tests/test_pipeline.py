"""The pipeline's own decisions, without loading multi-billion-parameter models."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from PIL import Image

import worker
from pixalmlx import pipeline
from pixalmlx.runtime import InferenceRuntime

STAGES = ["preprocess_camera", "sparse_structure", "shape_lr", "coordinate_subdivision", "shape_hr",
          "shape_decode", "texture_flow", "texture_decode", "pbr_export"]


def arguments(tmp_path, *options):
    Image.new("RGB", (8, 8), "orange").save(tmp_path / "in.png")
    return worker.parse_args([
        "--image", str(tmp_path / "in.png"), "--output", str(tmp_path / "result.glb"),
        "--pixal3d-dir", str(tmp_path), "--dinov3-dir", str(tmp_path), "--naf", str(tmp_path / "naf.pth"),
        "--memory-budget-gb", "3", *options])


def run(args):
    with InferenceRuntime(memory_budget_bytes=int(args.memory_budget_gb * 1e9)) as runtime:
        with runtime.job(metadata=vars(args)):
            pipeline.Pipeline(args, runtime).run()
        return runtime.job_metadata


class TinyFlow(nn.Module):
    num_heads = 1
    model_channels = 64
    compute_dtype = None

    def __init__(self, **_shape):
        super().__init__()
        self.proj = nn.Linear(64, 64)
        self.blocks = []


class TinyStructureDecoder(nn.Module):
    def __call__(self, latent):
        return mx.ones((1, 1, 64, 64, 64)) * (mx.arange(64) < 2)


class TinyLatentDecoder(nn.Module):
    def __init__(self, out_channels, final_upsample_eval_interval, **_options):
        super().__init__()
        assert final_upsample_eval_interval == 1
        self.out_channels = out_channels

    def upsample(self, latent, coords, upsample_times):
        return mx.array([[0, 0, 0, 0], [0, 511, 511, 511], [0, 255, 511, 511]])

    def __call__(self, latent, coords, return_subs=False, guide_subs=None):
        result = mx.zeros((2, self.out_channels)), mx.zeros((2, 4), dtype=mx.int32)
        return (*result, ["subdivision"]) if return_subs else result


@pytest.fixture
def stages(monkeypatch):
    """Replace every model, and record what the pipeline asks of it."""
    seen = {"samples": [], "projections": [], "meshes": [], "exports": []}

    def extract(image, _dinov3, grid_resolution, image_size, camera, coords=None, **_options):
        seen["projections"].append((grid_resolution, image_size, None if coords is None else len(coords)))
        seen["camera"] = camera
        count = grid_resolution ** 3 if coords is None else len(coords)
        conditioning = {"global": mx.zeros((1, 5, 4), dtype=mx.float16), "proj": mx.ones((1, count, 4), dtype=mx.float16)}
        return conditioning, pipeline.ZeroConditioning({k: mx.zeros_like(v) for k, v in conditioning.items()})

    def sample(model, noise, positive, negative, progress, **options):
        seen["samples"].append({"model": model, "noise": np.array(noise), "positive": positive, "negative": negative,
                                **options})
        progress(options["steps"], options["steps"])
        return mx.zeros_like(noise)

    class Mesh:
        def __init__(self, features, coords, options):
            seen["meshes"].append((features.shape, coords.shape, options))

        def __enter__(self):
            return self

        def __exit__(self, *_exception):
            seen["mesh_closed"] = True

        def result(self):
            return {"vertices": np.eye(3), "faces": np.array([[0, 1, 2]]), "uvs": np.zeros((3, 2)), "raw_faces": 9,
                    "timings": {"mesh_cleanup_ms": 5}}

    monkeypatch.setattr(pipeline, "extract_proj_features", extract)
    monkeypatch.setattr(pipeline, "flow_euler_sample", sample)
    monkeypatch.setattr(pipeline, "MeshTask", Mesh)
    monkeypatch.setattr(pipeline, "NAF", lambda: type("Naf", (), {"upsampler": type("Upsampler", (), {})()})())
    monkeypatch.setattr(pipeline, "DINOv3ViT", nn.Module)
    for name in ("load_dinov3_weights", "load_naf_weights", "load_weights", "load_flow_weights"):
        monkeypatch.setattr(pipeline, name, lambda *_args: None)
    monkeypatch.setattr(pipeline, "Pixal3DSparseStructureFlowModel", TinyFlow)
    monkeypatch.setattr(pipeline, "Pixal3DSLatFlowModel", TinyFlow)
    monkeypatch.setattr(pipeline, "SparseStructureDecoder", TinyStructureDecoder)
    monkeypatch.setattr(pipeline, "SLatDecoder", TinyLatentDecoder)
    monkeypatch.setattr(pipeline.Pipeline, "export", lambda _self, *inputs: seen["exports"].append(inputs))
    return seen


def test_run_visits_each_stage_once_and_reports_progress(tmp_path, stages, capsys):
    metadata = run(arguments(tmp_path, "--ss-steps", "3", "--lr-steps", "5", "--hr-steps", "7", "--texture-steps", "9"))
    markers = [line[4:-4] for line in capsys.readouterr().out.splitlines() if line.startswith("=== ")]
    assert [marker for marker in markers if not marker.startswith("progress")] == STAGES
    assert [marker for marker in markers if marker.startswith("progress")] == [
        "progress 3/3", "progress 5/5", "progress 7/7", "progress 9/9"]
    assert [sample["steps"] for sample in stages["samples"]] == [3, 5, 7, 9]
    # The texture stage reuses the projection of the HR shape stage.
    lr = len(stages["samples"][1]["noise"])
    assert stages["projections"] == [(16, 512, None), (32, 512, lr), (32, 1024, 3)]
    assert stages["samples"][3]["concat_cond"].shape == (3, 32)
    assert "concat_cond" not in stages["samples"][2]
    assert metadata["hr_tokens"] == 3 and metadata["mesh_cleanup_ms"] == 5
    assert stages["mesh_closed"] and len(stages["exports"]) == 1


def test_every_stage_has_its_own_noise(tmp_path, stages):
    run(arguments(tmp_path, "--seed", "7"))
    for offset, sample in enumerate(stages["samples"]):
        expected = np.array(mx.random.normal(sample["noise"].shape, key=mx.random.key(7 + offset)))
        np.testing.assert_array_equal(sample["noise"], expected)


@pytest.mark.parametrize("bits", [0, 4, 8])
def test_structure_flow_gets_float32_inputs_and_keeps_packed_weights(tmp_path, stages, bits):
    run(arguments(tmp_path, "--quantize", str(bits)))
    structure = stages["samples"][0]
    for values in (structure["positive"], structure["negative"]):
        assert {value.dtype for value in values.values()} == {mx.float32}
    assert isinstance(structure["negative"], pipeline.ZeroConditioning)
    assert stages["samples"][1]["positive"]["proj"].dtype == mx.float16
    for sample in stages["samples"]:
        weight = sample["model"].proj.weight
        assert weight.dtype == (mx.uint32 if bits else mx.float32)


def test_sampler_settings_reach_only_their_stage(tmp_path, stages):
    run(arguments(tmp_path, "--guidance-reuse", "2", "--samplers",
                  '{"shape_slat_sampler": {"guidance_strength": 3.5, "guidance_end": 0.8}}'))
    structure, lr, hr, texture = stages["samples"]
    assert structure["guidance_strength"] == 7.5 and structure["guidance_interval"] == (0.6, 1.0)
    for sample in (lr, hr):
        assert sample["guidance_strength"] == 3.5 and sample["guidance_interval"] == (0.6, 0.8)
    assert texture["guidance_strength"] == 1.0
    assert all(sample["guidance_reuse"] == 2 for sample in stages["samples"])
    with pytest.raises(ValueError, match="Unknown sampler setting"):
        pipeline.tuned_sampler("tex_slat_sampler", {"tex_slat_sampler": {"steps": 3}})


def test_mesh_options_reach_the_mesh_process(tmp_path, stages):
    run(arguments(tmp_path, "--target-faces", "123", "--max-faces", "456", "--keep-largest", "--no-cleanup"))
    [(features, coords, options)] = stages["meshes"]
    assert features == (2, 7) and coords == (2, 4)
    assert options == pipeline.MeshOptions(resolution=512, target_faces=123, max_faces=456, no_cleanup=True,
                                           keep_largest=True)


def test_token_budget_is_inclusive_and_never_lowers_the_resolution(tmp_path, stages):
    run(arguments(tmp_path, "--max-tokens", "3"))
    with pytest.raises(ValueError, match="Active tokens=3, limit=2. Resolution remains fixed at 512"):
        run(arguments(tmp_path, "--max-tokens", "2"))
    with pytest.raises(ValueError, match="Active tokens=0"):
        pipeline.check_tokens(0, 1)


def test_samples_are_reused_until_an_input_changes(tmp_path, stages):
    for name in pipeline.CHECKPOINTS.values():
        (tmp_path / "ckpts").mkdir(exist_ok=True)
        (tmp_path / "ckpts" / name).write_bytes(b"weights")

    def job(*options):
        stages["samples"].clear()
        metadata = run(arguments(tmp_path, *options))
        for path in tmp_path.glob("*.next"):
            path.replace(path.with_suffix(".previous"))
        return [metadata[f"{stage}_cache_hit"] for stage in ("ss", "lr", "hr", "texture")]

    assert job() == [False] * 4
    assert job("--target-faces", "50") == [True] * 4 and not stages["samples"]
    assert job("--texture-steps", "4") == [True, True, True, False]
    assert job("--texture-steps", "4", "--guidance-reuse", "2") == [False] * 4
    assert job("--texture-steps", "4", "--guidance-reuse", "2", "--seed", "1") == [False] * 4


def test_estimated_camera_uses_the_conditioning_image(tmp_path, stages, monkeypatch):
    def estimate(image, checkpoint):
        assert checkpoint == "moge.pt" and image.getpixel((0, 0)) == (0, 0, 0)
        return 0.6

    monkeypatch.setattr(pipeline, "estimate_fov", estimate)
    args = arguments(tmp_path, "--moge", "moge.pt")
    Image.new("RGBA", (8, 8), (255, 255, 255, 0)).save(tmp_path / "in.png")
    with Image.open(tmp_path / "in.png") as image:
        image.putpixel((4, 4), (255, 255, 255, 255))
        image.save(tmp_path / "in.png")
    metadata = run(args)
    assert stages["camera"]["camera_angle_x"] == 0.6
    assert metadata["estimated_fov_degrees"] == pytest.approx(34.377, abs=0.01)


def test_conditioning_image_applies_orientation_and_hides_transparent_colors(tmp_path):
    source = Image.new("RGBA", (3, 2), (255, 0, 0, 0))
    source.putpixel((0, 0), (0, 200, 100, 255))
    exif = source.getexif()
    exif[0x0112] = 6  # Rotated: the first pixel belongs in the top right corner.
    source.save(tmp_path / "in.png", exif=exif)
    prepared = pipeline.conditioning_image(tmp_path / "in.png", tmp_path / "result.glb")
    with Image.open(prepared) as image:
        assert image.mode == "RGB" and image.size == (2, 3)
        assert image.getpixel((1, 0)) == (0, 200, 100)
        assert image.getpixel((0, 0)) == (0, 0, 0)
    Image.new("RGBA", (2, 2), (255, 0, 0, 0)).save(tmp_path / "empty.png")
    with pytest.raises(ValueError, match="no foreground"):
        pipeline.conditioning_image(tmp_path / "empty.png", tmp_path / "result.glb")


@pytest.mark.parametrize("options", [
    ["--ss-steps", "0"], ["--texture-steps", "101"], ["--lr-steps", "1.5"], ["--guidance-reuse", "0"],
    ["--samplers", "[]"], ["--moge", "moge.pt", "--fov-degrees", "40"], ["--max-faces", "-1"],
])
def test_invalid_options_stop_before_any_model_loads(tmp_path, options):
    with pytest.raises(SystemExit) as error:
        arguments(tmp_path, *options)
    assert error.value.code == 2
