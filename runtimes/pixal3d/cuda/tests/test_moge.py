"""MoGe-2 without its weights: structure, geometry and checkpoint checks."""

import math

import numpy as np
import pytest
import torch

from pixalcuda.moge import estimate_fov, load_moge
from pixalcuda.moge.dinov2 import DinoV2
from pixalcuda.moge.model import CONFIG, UNUSED_TENSORS, MoGe, solve_focal, view_plane


@pytest.fixture(scope="module")
def meta_model():
    with torch.device("meta"):
        return MoGe().eval()


def test_parameters_have_the_names_and_shapes_of_the_checkpoint(meta_model):
    state = meta_model.state_dict()
    # The official file has 483 tensors with 326,209,227 numbers.
    unused = 1024 + 2 * (1024 * 1024 + 1024) + 1024 + 1
    assert len(state) == 483 - len(UNUSED_TENSORS)
    assert sum(value.numel() for value in state.values()) == 326_209_227 - unused
    for name, shape in {
        "encoder.backbone.pos_embed": (1, 1370, 1024), "encoder.backbone.blocks.23.attn.qkv.weight": (3072, 1024),
        "encoder.output_projections.3.weight": (1024, 1024, 1, 1), "neck.input_blocks.0.weight": (1024, 1026, 1, 1),
        "neck.res_blocks.1.1.layers.5.weight": (256, 256, 3, 3), "neck.resamplers.2.0.weight": (128, 64, 2, 2),
        "points_head.resamplers.3.1.weight": (32, 64, 3, 3), "points_head.output_blocks.4.weight": (3, 32, 1, 1),
        "mask_head.output_blocks.4.weight": (1, 32, 1, 1),
    }.items():
        assert tuple(state[name].shape) == shape


@pytest.mark.parametrize("height,width", [(512, 512), (300, 700)])
def test_the_network_returns_one_point_per_pixel(meta_model, height, width):
    points, mask = meta_model(torch.zeros((1, 3, height, width), device="meta"))
    assert points.shape == (height, width, 3) and mask.shape == (height, width)


def test_position_embedding_is_resized_only_when_needed():
    with torch.device("meta"):
        backbone = DinoV2()
    backbone.pos_embed = torch.nn.Parameter(torch.arange(1370.)[None, :, None].expand(1, -1, 1024).clone())
    assert backbone.position_embedding(37, 37) is backbone.pos_embed
    resized = backbone.position_embedding(24, 60)
    assert resized.shape == (1, 24 * 60 + 1, 1024)
    assert resized[0, 0, 0] == 0
    rows = resized[0, 1:, 0].reshape(24, 60)
    assert (rows.diff(dim=0) > 0).all() and (rows.diff(dim=1) > 0).all()


def test_focal_and_depth_shift_are_recovered_together():
    generator = np.random.default_rng(0)
    plane = generator.uniform(-0.7, 0.7, (500, 2))
    depth = generator.uniform(2, 4, 500)
    points = np.column_stack((plane * depth[:, None] / 1.8, depth - 1.2))
    assert solve_focal(plane, points) == pytest.approx(1.8, rel=1e-3)


@pytest.mark.parametrize("height,width,degrees", [(512, 512, 30), (512, 512, 80), (300, 700, 60)])
def test_field_of_view_of_a_known_camera(height, width, degrees):
    plane = view_plane(height, width, width / height, "cpu").permute(1, 2, 0)
    edge = (width / height) / math.sqrt(1 + (width / height) ** 2)
    focal = edge / math.tan(math.radians(degrees) / 2)
    depth = 3 + plane[..., :1].sin() + 0.5 * plane[..., 1:].cos()
    points = torch.cat((plane * depth / focal, depth - 0.7), -1)
    mask = plane.norm(dim=-1) < 0.6
    points[~mask] = 1000  # The background must not count.
    assert estimate_fov(lambda image: (points, mask), torch.zeros(1, 3, height, width)) == pytest.approx(degrees, abs=0.05)
    with pytest.raises(ValueError, match="Set the field of view"):
        estimate_fov(lambda image: (points, mask & False), torch.zeros(1, 3, height, width))


def test_other_checkpoints_are_rejected(tmp_path):
    torch.save({"model_config": {**CONFIG, "normal_head": {}}, "model": {}}, tmp_path / "normal.pt")
    with pytest.raises(ValueError, match="Unsupported MoGe checkpoint"):
        load_moge(tmp_path / "normal.pt", "cpu")
    torch.save({"model_config": CONFIG, "model": {}}, tmp_path / "empty.pt")
    with pytest.raises(ValueError, match="missing="):
        load_moge(tmp_path / "empty.pt", "cpu")
