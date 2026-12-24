"""Tests for loading real Pixal3D checkpoints into MLX models.

These tests require the actual Pixal3D checkpoints from HuggingFace.
They verify that weight names map correctly and that the loaded model
can produce non-trivial output (not zeros/NaN).
"""

import os
import pytest
import mlx.core as mx

from pixalmlx.models.pixal3d_flow import Pixal3DSparseStructureFlowModel
from pixalmlx.weight_loader import load_weights


SS_FLOW_CKPT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--TencentARC--Pixal3D/"
    "snapshots/0b31f9160aa400719af409098bff7936a932f726/"
    "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors"
)

needs_checkpoint = pytest.mark.skipif(
    not os.path.exists(SS_FLOW_CKPT),
    reason="Pixal3D SS flow checkpoint not downloaded"
)


@pytest.fixture(scope="module")
def model():
    model = Pixal3DSparseStructureFlowModel(
        in_channels=8, out_channels=8,
        model_channels=1536, num_heads=12,
        num_blocks=30, mlp_hidden=8192,
        context_channels=1024, proj_in_channels=1024,
        resolution=16,
    )
    # Fails when a parameter has no weight, or one of another shape.
    load_weights(model, SS_FLOW_CKPT)
    return model


@needs_checkpoint
def test_loaded_model_produces_nonzero_output(model):
    R = 16
    x = mx.random.normal((1, 8, R, R, R))
    cond = {
        'global': mx.random.normal((1, 5, 1024)),
        'proj': mx.random.normal((1, R ** 3, 1024)),
    }

    out = model(x, mx.array([0.5]), cond)
    mx.eval(out)

    assert out.shape == (1, 8, R, R, R)
    assert not mx.any(mx.isnan(out)).item(), "Output contains NaN"
    assert float(mx.mean(mx.abs(out))) > 1e-6, "Output is all zeros"


@needs_checkpoint
def test_proj_linear_weights_are_nontrivial(model):
    weight = model.blocks[0].cross_attn.proj_linear.weight
    assert float(mx.mean(mx.abs(weight))) > 1e-6, "proj_linear was not loaded"
