"""T-Flow on Metal. Used for the published layout: 768 channels in 12 heads."""
import mlx.core as mx
import torch
from torch import nn
from torch.nn import functional as F

from ..layers import rotate
from . import kernels, probes
from .fallback import probe
from .layers import ContextCache, MetalMlp


def _keys_values(layer, context):
    k, v = layer.kv_ca(context).view(1, -1, 2, 12, 64).permute(2, 0, 3, 1, 4)
    return kernels.array(layer.norm_k_ca(k)), kernels.array(v)


def _attended(projection, heads):
    attended = mx.fast.scaled_dot_product_attention(*heads, scale=0.125)
    return projection.parts(attended[0].transpose(1, 0, 2).reshape(-1, 768))


def _attention(projection, heads):
    return kernels.tensor(kernels.with_bias(_attended(projection, heads)), torch.float32)


class MetalTopologyBlock(nn.Module):
    """T-Flow attention on Metal, with the residuals in PyTorch or on Metal."""

    def __init__(self, layer, cache):
        super().__init__()
        self.layer = layer
        self._cache = cache
        self.heads_verified = None

    def _heads(self, packed, norms, phases=None):
        if self.heads_verified:
            return kernels.metal_topology_heads(packed, norms, phases)

        reference = []
        for i, x in enumerate(kernels.tensor(packed, torch.float32).unbind(1)):
            if i < len(norms):
                x = norms[i](x)
                if phases is not None:
                    x = rotate(x, phases)
            reference.append(kernels.attention_layout(kernels.array(x))[0])
        if self.heads_verified is None:
            if not probes.verify_heads("topology", reference, kernels.metal_topology_heads, packed, norms, phases):
                self.heads_verified = False
        return reference

    def forward(self, x, mod, phases, context):
        layer = self.layer
        shift, scale, gate, cross_gate, shift2, scale2, gate2 = layer.adaLN_modulation(mod).chunk(7, dim=1)
        h = layer.norm1(x) * (1 + scale) + shift
        packed = layer.qkv.project(kernels.array(h)).reshape(-1, 3, 12, 64)
        heads = self._heads(packed, (layer.norm_q, layer.norm_k), phases)
        x = x + gate * _attention(layer.proj_out, heads)

        query = layer.q_ca.project(kernels.array(layer.norm_ca(x))).reshape(-1, 1, 12, 64)
        q, = self._heads(query, (layer.norm_q_ca,))
        x = x + cross_gate * _attention(layer.proj_ca_out, (q, *self._cache.keys_values(layer, context)))
        # Only switch after both self Q/K/V and the cross query matched.
        if self.heads_verified is None:
            self.heads_verified = True
        h = layer.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * layer.mlp(h)

    def metal(self, x, activated, phases, context):
        """Used after both sets of attention heads were checked."""
        layer = self.layer
        mod = layer.adaLN_modulation[1].project(activated).astype(mx.float32).reshape(7, 768)
        shift, scale, gate, cross_gate, shift2, scale2, gate2 = (mod[i] for i in range(7))
        h = kernels.flow_norm(x, 1 + scale, shift)
        packed = layer.qkv.project(h).reshape(-1, 3, 12, 64)
        heads = kernels.metal_topology_heads(packed, (layer.norm_q, layer.norm_k), phases)
        x = kernels.flow_residual(x, _attended(layer.proj_out, heads), gate)

        query = layer.q_ca.project(kernels.flow_norm(x)).reshape(-1, 1, 12, 64)
        q, = kernels.metal_topology_heads(query, (layer.norm_q_ca,), None)
        kv = self._cache.keys_values(layer, context)
        x = kernels.flow_residual(x, _attended(layer.proj_ca_out, (q, *kv)), cross_gate)
        h = kernels.flow_norm(x, 1 + scale2, shift2)
        return kernels.flow_residual(x, layer.mlp.parts(h), gate2)


class TopologyFlowStack(nn.Module):
    """Keep the T-Flow residuals on Metal, once that gave the same result for this size."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks
        self._verified_shape = None
        self._disabled = False

    def _metal(self, x, mod, phases, context):
        h = kernels.array(x, mx.float32)
        activated = kernels.array(F.silu(mod))
        phases = kernels.phase_pairs(phases)
        for block in self.blocks:
            h = block.metal(h, activated, phases, context)
            # Limit the live graph without reading the residual back to Torch.
            mx.eval(h)
        return kernels.tensor(h, torch.float32)

    def _matches_reference(self, reference, *args):
        if not all(block.heads_verified for block in self.blocks):
            return False  # The block has already reported its kernel.
        return bool(probe("LATO.2 topology flow stack", lambda: torch.equal(
            self._metal(*args).view(torch.int32), reference.view(torch.int32))))

    def forward(self, x, mod, phases, context):
        shape = x.shape, context.shape
        if self._verified_shape == shape:
            return self._metal(x, mod, phases, context)

        # Run the reference path first. This also verifies each layer's head transforms.
        reference = x
        for block in self.blocks:
            reference = block(reference, mod, phases, context)
        if not self._disabled:
            if self._matches_reference(reference, x, mod, phases, context):
                self._verified_shape = shape
            else:
                self._disabled = True
        return reference


def _matches(layer):
    """Whether the kernels, which have fixed shapes, fit this block."""
    return (layer.heads == 12 and layer.width == 64
            and all(norm.normalized_shape == (768,) and norm.eps == 1e-6
                    for norm in (layer.norm1, layer.norm_ca, layer.norm2))
            and all(norm.eps == 1e-5 for norm in (layer.norm_q, layer.norm_k, layer.norm_q_ca, layer.norm_k_ca))
            and isinstance(layer.mlp, MetalMlp))


def fuse(model):
    """Swap the blocks of a T-Flow whose layers are already on Metal."""
    if not all(_matches(block) for block in model.blocks):
        return
    cache = ContextCache(_keys_values)
    model.blocks = nn.ModuleList([TopologyFlowStack(
        nn.ModuleList(MetalTopologyBlock(block, cache) for block in model.blocks))])
