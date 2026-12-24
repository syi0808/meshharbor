"""Runs the heavy layers of PyTorch models on Metal.

`convert` swaps layers of a loaded model for Metal versions. The model keeps its interface:
it takes and returns PyTorch tensors on the CPU.
"""
import mlx.core as mx
from torch import nn

from ..layers import DotProductAttention
from ..models import TopologyFlow, VertexFlow
from ..models.topology import ConnectionPredictor
from ..sparse_conv import SparseConv3d
from . import topology_flow, vertex_flow
from .layers import (
    MetalAttention, MetalConnectionPredictor, MetalConv3d, MetalLinear, MetalMlp, MetalSparseConv3d)

FREE_BUFFER_BYTES = 128 * 1024 * 1024


def prepare():
    if not mx.metal.is_available():
        raise RuntimeError("LATO.2 MLX requires Apple Silicon with Metal")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(FREE_BUFFER_BYTES)


def convert(model):
    """Swap the layers in place and return the model."""
    model = _convert(model)
    if isinstance(model, VertexFlow):
        vertex_flow.fuse(model)
    elif isinstance(model, TopologyFlow):
        topology_flow.fuse(model)
    return model


def _convert(module):
    # Compare types exactly: PyTorch's own subclasses of Linear are used through their weights.
    if type(module) is nn.Linear:
        return MetalLinear(module)
    if type(module) is nn.Conv3d:
        return MetalConv3d(module)
    if type(module) is SparseConv3d:
        return MetalSparseConv3d(module)
    if type(module) is DotProductAttention:
        return MetalAttention()
    for name, child in list(module.named_children()):
        setattr(module, name, _convert(child))
    if type(module) is nn.Sequential and [type(layer) for layer in module] == [MetalLinear, nn.GELU, MetalLinear]:
        return MetalMlp(*module)
    if type(module) is ConnectionPredictor:
        return MetalConnectionPredictor(module.mlp)
    return module
