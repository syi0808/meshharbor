"""Loading decoder and flow checkpoints without a second copy in memory."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from pixalmlx.weight_loader import load_flow_weights, load_weights

WEIGHTS = {
    "weight": mx.array([[1.0001, -0.33333], [0.1, 0.0]]),
    "bias": mx.array([1.1, 2.2], dtype=mx.float16),
    "rope_phases": mx.zeros((2, 3)),
}


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_flow_weights_are_rounded_to_float16_before_the_cast(tmp_path, dtype):
    path = str(tmp_path / "fixture.safetensors")
    mx.save_safetensors(path, WEIGHTS)
    decoder, flow = nn.Linear(2, 2), nn.Linear(2, 2)
    load_weights(decoder, path)
    load_flow_weights(flow, path, dtype)
    for key in ("weight", "bias"):
        assert decoder[key].dtype == mx.float16 and flow[key].dtype == dtype
        assert decoder[key].tolist() == flow[key].tolist()
    assert flow.weight[0, 0].item() == 1.0


@pytest.mark.parametrize("load", [load_weights, load_flow_weights])
@pytest.mark.parametrize("change", [{"weight": mx.zeros((2, 3))}, {"bias": mx.zeros((2, 1, 1))}, {}])
def test_missing_or_mismatched_weights_are_not_silently_initialized(tmp_path, load, change):
    path = str(tmp_path / "fixture.safetensors")
    weights = WEIGHTS | change
    if not change:
        del weights["bias"]
    mx.save_safetensors(path, weights)
    with pytest.raises(ValueError):
        load(nn.Linear(2, 2), path)


def test_only_dense_convolutions_change_their_axis_order(tmp_path):
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = {"weight": mx.zeros((4, 3, 3, 3, 2))}
            self.sparse = {"weight": mx.zeros((4, 3, 3, 3, 2))}

    path = str(tmp_path / "fixture.safetensors")
    dense, sparse = mx.random.normal((4, 2, 3, 3, 3)), mx.random.normal((4, 3, 3, 3, 2))
    mx.save_safetensors(path, {"dense.weight": dense, "sparse.weight": sparse})
    model = Decoder()
    load_weights(model, path)
    assert mx.array_equal(model.dense["weight"], dense.transpose(0, 2, 3, 4, 1).astype(mx.float16))
    assert mx.array_equal(model.sparse["weight"], sparse.astype(mx.float16))
