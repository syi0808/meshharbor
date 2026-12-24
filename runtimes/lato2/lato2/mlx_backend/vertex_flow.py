"""V-Flow on Metal. Used for the published layout: 768 channels in 12 heads."""
import mlx.core as mx
import torch
from torch import nn
from torch.nn import functional as F

from ..layers import Attention, LayerNorm32, ModulatedCrossBlock, rotate
from . import kernels, probes
from .layers import ContextCache, MetalMlp

# One block at about 8k voxels uses 460 MiB of temporary buffers.
STACK_CACHE_BYTES = 512 * 1024 * 1024


def _keys_values(layer, context):
    kv = layer.to_kv.project(kernels.array(context)).reshape(-1, 2, layer.heads, 64)
    return kernels.attention_layout(kv[:, 0], kv[:, 1])


def _attended(layer, heads):
    attended = mx.fast.scaled_dot_product_attention(*heads, scale=0.125)
    return layer.to_out.parts(attended[0].transpose(1, 0, 2).reshape(-1, 768))


class VertexSelfAttention(nn.Module):
    def __init__(self, layer, share_guidance):
        super().__init__()
        self.layer = layer
        self._share_guidance = share_guidance
        self._pending_guidance = None
        self._heads_verified = None

    def _heads(self, packed, bias, phases):
        if self._heads_verified:
            return kernels.metal_vertex_heads(self.layer, packed, bias, phases)
        projected = packed if bias is None else packed + bias.reshape(packed.shape[1:])
        q, k = kernels.tensor(projected[:, :2], torch.float32).unbind(1)
        q, k = rotate(q, phases), rotate(k, phases)
        q, k = kernels.array(self.layer.q_rms_norm(q)), kernels.array(self.layer.k_rms_norm(k))
        reference = kernels.attention_layout(q, k, projected[:, 2])
        if self._heads_verified is None:
            self._heads_verified = bool(probes.verify_heads(
                "vertex", reference, kernels.metal_vertex_heads, self.layer, packed, bias, phases))
        return reference

    def _take_guidance(self, features, phases):
        # The two guidance branches have the same input up to the first cross-
        # attention. Consume a match once, checking the actual projection input
        # and positions rather than relying on the order of calls.
        if self._pending_guidance is None:
            return None
        previous, positions, output = self._pending_guidance
        self._pending_guidance = None
        if (torch.equal(positions, phases)
                and mx.array_equal(previous.view(mx.uint16), features.view(mx.uint16)).item()):
            return output
        return None

    def parts(self, features, phases):
        """Return the output matrix product and its pending FP16 bias."""
        output = self._take_guidance(features, phases)
        if output is not None:
            return output
        packed, bias = self.layer.to_qkv.parts(features)
        heads = self._heads(packed.reshape(-1, 3, 12, 64), bias, phases)
        output = _attended(self.layer, heads)
        if self._share_guidance:
            self._pending_guidance = features, phases.clone(), output
        return output

    def forward(self, x, phases):
        return kernels.tensor(kernels.with_bias(self.parts(kernels.array(x), phases)), x.dtype)


class VertexCrossAttention(nn.Module):
    def __init__(self, layer, cache):
        super().__init__()
        self.layer = layer
        self._cache = cache
        self._null_row = None
        self._null_shape = None

    def null_row(self, features, context):
        """The one row that an all-zero context adds to every vertex, once it is known."""
        return self._null_row if self._null_shape == (features.shape, context.shape) else None

    def parts(self, features, context, null):
        """Return the output matrix product and its pending FP16 bias."""
        q = self.layer.to_q.project(features).reshape(-1, 12, 64)
        # The all-zero branch must not evict the positive context.
        kv = _keys_values(self.layer, context) if null else self._cache.keys_values(self.layer, context)
        projection = _attended(self.layer, kernels.attention_layout(q) + kv)
        if not null:
            return projection
        # With all-zero context, projected keys and values are identical.
        # Keep one row only after checking a full-size Metal evaluation.
        projected = kernels.with_bias(projection)
        bits = projected.view(mx.uint16)
        if mx.array_equal(bits, mx.broadcast_to(bits[:1], bits.shape)).item():
            self._null_row = projected[0].astype(mx.float32)
            mx.eval(self._null_row)
            self._null_shape = features.shape, context.shape
        return projected, None

    def forward(self, x, context):
        null = not torch.count_nonzero(context)
        row = self.null_row(x, context) if null else None
        if row is not None:
            return kernels.tensor(row, x.dtype).expand_as(x)
        return kernels.tensor(kernels.with_bias(self.parts(kernels.array(x), context, null)), x.dtype)


def _metal_block(block, x, activated, context, phases, null):
    mod = block.adaLN_modulation[1].project(activated).astype(mx.float32).reshape(6, 768)
    shift, scale, gate, shift2, scale2, gate2 = (mod[i] for i in range(6))
    h = kernels.flow_norm(x, 1 + scale, shift)
    attention = block.self_attn.parts(h, phases)

    cross = block.cross_attn
    row = cross.null_row(x, context) if null else None
    x = kernels.flow_residual(x, attention, gate, row)
    if row is None:
        h = kernels.vertex_cross_input(block, x)
        x = kernels.flow_residual(x, cross.parts(h, context, null))

    h = kernels.flow_norm(x, 1 + scale2, shift2)
    return kernels.flow_residual(x, block.mlp.mlp.parts(h), gate2)


class VertexFlowStack(nn.Module):
    """Keep the residual stream on Metal across the V-Flow blocks."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks
        self._verified = None

    def forward(self, features, mod, context, phases):
        if self._verified is None:
            self._verified = bool(probes.verify_vertex_transforms(self.blocks[0], features, mod))
        if not self._verified:
            for block in self.blocks:
                features = block(features, mod, context, phases)
            return features

        x = kernels.array(features, mx.float32)
        activated = kernels.array(F.silu(mod))
        null = not torch.count_nonzero(context)
        # Let the next block reuse the temporary buffers instead of repeatedly
        # evicting and reallocating them. MLX's free-buffer limit is worker-wide.
        previous_limit = mx.set_cache_limit(STACK_CACHE_BYTES)
        try:
            for block in self.blocks:
                x = _metal_block(block, x, activated, context, phases, null)
                mx.eval(x)
        finally:
            mx.set_cache_limit(previous_limit)
        return kernels.tensor(x, torch.float32)


def _matches(block):
    """Whether the kernels, which have fixed shapes, fit this block."""
    own, cross = block.self_attn, block.cross_attn
    return (isinstance(block, ModulatedCrossBlock)
            and all(isinstance(norm, LayerNorm32) and norm.normalized_shape == (768,) and norm.eps == 1e-6
                    for norm in (block.norm1, block.norm2, block.norm3))
            and isinstance(own, Attention) and own.heads == cross.heads == 12
            and own.qk_rms_norm and not cross.qk_rms_norm and isinstance(block.mlp.mlp, MetalMlp))


def fuse(model):
    """Swap the blocks of a V-Flow whose layers are already on Metal."""
    if not all(_matches(block) for block in model.blocks):
        return
    cache = ContextCache(_keys_values)
    for index, block in enumerate(model.blocks):
        # Only the first block sees the same input in both guidance branches.
        block.self_attn = VertexSelfAttention(block.self_attn, share_guidance=index == 0)
        block.cross_attn = VertexCrossAttention(block.cross_attn, cache)
    model.blocks = nn.ModuleList([VertexFlowStack(model.blocks)])
