"""Replacements for the pinned LATO.2 modules and operators, and their fallbacks."""
import functools
import itertools
import sys
import types

import mlx.core as mx
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import mlx_kernels as kernels
import mlx_probes as probes
from mlx_fallback import _meshharbor_probe


def linear(module, value):
    return kernels.tensor(kernels.project(module, kernels.array(value)), value.dtype)


def _bias_gelu(hidden, bias, table):
    # Both flow MLPs and the connection predictor use whole half4 rows.
    if (bias is not None and hidden.size and hidden.shape[-1] in (256, 3072)
            and bias.shape == (hidden.shape[-1],) and hidden.dtype == bias.dtype == mx.float16):
        kernel = probes.bias_gelu_kernel()
        if kernel is not None:
            return kernels.metal_bias_gelu(kernel, hidden, bias, table)
    values = hidden if bias is None else hidden + bias
    return mx.take(table, values.view(mx.uint16))


def _mlp_parts(layers, value):
    kernel, bias = kernels.weights(layers[0])
    activated = _bias_gelu(value @ kernel.T, bias, kernels.gelu_table(layers[1].approximate))
    return kernels.projection_parts(layers[2], activated)


def _gelu_mlp(layers, value):
    return kernels.tensor(kernels.with_bias(_mlp_parts(layers, value)), torch.float32)


class FlowMLP(nn.Sequential):
    """Keep the expanded hidden layer on Metal across both projections."""

    def forward(self, source):
        dense = torch.is_tensor(source)
        x = source if dense else source.feats
        if self.training or torch.is_grad_enabled() or x.dtype != torch.float32:
            return super().forward(source)
        result = _gelu_mlp(self, kernels.array(x))
        return result if dense else source.replace(result)


def single_mesh_broadcast(original):
    """Use a read-only view for the pinned sparse block's per-mesh operands."""
    def broadcast(input, other):
        features = input.feats
        if (not torch.is_grad_enabled() and input.shape[0] == 1
                and input.layout == [slice(0, len(features))] and other.shape == input.shape
                and other.dtype == features.dtype and other.device == features.device):
            return other.expand_as(features)
        return original(input, other)

    return broadcast


class TopologyConnections(nn.Module):
    """Score both endpoint orders without building two FP32 pair buffers on the CPU."""

    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, vert_feat_u, vert_feat_v):
        if (self.training or torch.is_grad_enabled() or vert_feat_u.dtype != torch.float32
                or vert_feat_v.dtype != torch.float32):
            return self.predictor(vert_feat_u, vert_feat_v)
        u, v = kernels.array(vert_feat_u), kernels.array(vert_feat_v)
        layers = self.predictor.mlp
        uv = _gelu_mlp(layers, mx.concatenate((u, v), axis=-1))
        vu = _gelu_mlp(layers, mx.concatenate((v, u), axis=-1))
        # Keep the original FP32 symmetrization before the decoder thresholds edges.
        return ((uv + vu) / 2.0).squeeze(-1)


class FlowKVCache:
    """One conditioning snapshot shared by the frozen blocks of one flow."""

    def __init__(self, project):
        self._project = project
        self._snapshot = None
        self._kv = {}

    def keys_values(self, layer, context):
        # V-Flow reuses the input, T-Flow rebuilds it. Compare FP32 bits,
        # not object identity or storage addresses (including in-place edits).
        bits = context.view(torch.int32)
        if self._snapshot is None or not torch.equal(bits, self._snapshot):
            self._snapshot = bits.clone()
            self._kv.clear()
        if layer not in self._kv:
            self._kv[layer] = self._project(layer, context)
        return self._kv[layer]


def _vertex_kv(layer, context):
    heads = layer.num_heads
    kv = kernels.project(layer.to_kv, kernels.array(context)).reshape(-1, 2, heads, layer.channels // heads)
    return kernels.attention_layout(kv[:, 0], kv[:, 1])


def _supports_vertex_heads(layer, source, packed):
    return (packed.shape[1:] == (3, 12, 64) and packed.dtype == mx.float16
            and source.coords.shape == (len(packed), 4) and hasattr(mx.fast, "metal_kernel")
            and type(layer.rope).__name__ == "RotaryPositionEmbedder" and layer.rope.freq_dim == 10
            and all(type(norm).__name__ == "SparseMultiHeadRMSNorm" and norm.scale == 8
                    and norm.gamma.shape == (12, 64) and norm.gamma.dtype == torch.float32
                    for norm in (layer.q_rms_norm, layer.k_rms_norm)))


class VertexAttention(nn.Module):
    """The pinned single-mesh V-Flow uses full attention and no padding."""

    def __init__(self, layer, *, share_guidance=False, kv_cache=None):
        super().__init__()
        self.layer = layer
        self._share_guidance = share_guidance
        self._pending_guidance = None
        self._kv_cache = kv_cache
        self._null_shape = None
        self._heads_verified = None

    def _self_heads(self, source, packed, bias=None):
        layer = self.layer
        supported = (self._heads_verified is not False and _supports_vertex_heads(layer, source, packed)
                     and (bias is None or (bias.shape == (2304,) and bias.dtype == mx.float16)))
        if supported and self._heads_verified:
            return kernels.metal_vertex_heads(layer, source, packed, bias)

        projected = packed if bias is None else packed + bias.reshape(packed.shape[1:])
        q, k = kernels.tensor(projected[:, :2], source.feats.dtype).unbind(1)
        q, k = layer.rope(q, k, source.coords[:, 1:])
        q, k = kernels.array(layer.q_rms_norm(q)), kernels.array(layer.k_rms_norm(k))
        reference = kernels.attention_layout(q, k, projected[:, 2])
        if supported:
            self._heads_verified = probes.verify_heads(
                "vertex", reference, kernels.metal_vertex_heads, layer, source, packed, bias)
        return reference

    def _take_guidance_output(self, source, features):
        # The two CFG branches have the same input up to the first cross-
        # attention. Consume a match once, checking the actual projection
        # input and rotary inputs rather than relying on the order of calls.
        previous, coords, freqs, output = self._pending_guidance
        self._pending_guidance = None
        if (torch.equal(coords, source.coords) and torch.equal(freqs, self.layer.rope.freqs)
                and mx.array_equal(previous.view(mx.uint16), features.view(mx.uint16)).item()):
            return output
        return None

    def projection_parts(self, source, features, context=None, null=False):
        """Return the output matrix product and its pending FP16 bias."""
        layer = self.layer
        n = len(features)
        heads = layer.num_heads
        width = layer.channels // heads
        if context is None:
            if self._pending_guidance is not None:
                cached = self._take_guidance_output(source, features)
                if cached is not None:
                    return cached
            kernel, bias = kernels.weights(layer.to_qkv)
            packed = (features @ kernel.T).reshape(n, 3, heads, width)
            qkv = self._self_heads(source, packed, bias)
        else:
            q = kernels.project(layer.to_q, features).reshape(n, heads, width)
            # The all-zero branch must not evict the positive context.
            kv = (_vertex_kv(layer, context) if null or self._kv_cache is None
                  else self._kv_cache.keys_values(layer, context))
            qkv = kernels.attention_layout(q) + kv
        attended = mx.fast.scaled_dot_product_attention(*qkv, scale=width ** -0.5)
        output = attended[0].transpose(1, 0, 2).reshape(n, layer.channels)
        projection = kernels.projection_parts(layer.to_out, output)
        if context is None and self._share_guidance:
            self._pending_guidance = features, source.coords.clone(), layer.rope.freqs.clone(), projection
        # With all-zero context, projected keys and values are identical.
        # Keep one row only after checking a full-size Metal evaluation.
        if null:
            projected = kernels.with_bias(projection)
            bits = projected.view(mx.uint16)
            if mx.array_equal(bits, mx.broadcast_to(bits[:1], bits.shape)).item():
                self._null_row = kernels.tensor(projected[0], torch.float32)
                self._null_shape = (source.feats.shape, context.shape)
            return projected, None
        return projection

    def forward(self, source, context=None):
        x = source.feats
        if (self.training or torch.is_grad_enabled() or source.shape[0] != 1
                or x.dtype != torch.float32 or not len(x)
                or (context is not None and (context.ndim != 3 or context.shape[0] != 1
                                            or context.dtype != torch.float32))):
            return self.layer(source, context)

        null = context is not None and context.shape[1] and not torch.count_nonzero(context)
        if null and self._null_shape == (x.shape, context.shape):
            return source.replace(self._null_row.expand_as(x).clone())
        projection = self.projection_parts(source, kernels.array(x), context, null)
        return source.replace(kernels.tensor(kernels.with_bias(projection), x.dtype))


def _vertex_block(block, source, x, activated, context, null):
    mod = kernels.project(block.adaLN_modulation[1], activated).astype(mx.float32).reshape(6, 768)
    shift, scale, gate, shift2, scale2, gate2 = (mod[i] for i in range(6))
    h = kernels.flow_norm(x, 1 + scale, shift)
    attention = block.self_attn.projection_parts(source, h)

    cross = block.cross_attn
    if null and cross._null_shape == (source.feats.shape, context.shape):
        x = kernels.flow_residual(x, attention, gate, kernels.array(cross._null_row, mx.float32))
    else:
        x = kernels.flow_residual(x, attention, gate)
        h = kernels.vertex_cross_input(block, x)
        x = kernels.flow_residual(x, cross.projection_parts(source, h, context, null))

    h = kernels.flow_norm(x, 1 + scale2, shift2)
    return kernels.flow_residual(x, _mlp_parts(block.mlp.mlp, h), gate2)


class VertexFlowStack(nn.Module):
    """Keep the residual stream on Metal across the pinned V-Flow blocks."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks
        self._verified = None

    def forward(self, source, mod, context):
        features = source.feats
        supported = (not self.training and not torch.is_grad_enabled() and self._verified is not False
                     and source.shape == (1, 768) and features.ndim == 2 and features.shape[1] == 768
                     and len(features) and source.layout == [slice(0, len(features))]
                     and source.coords.shape == (len(features), 4) and mod.shape == (1, 768)
                     and context.ndim == 3 and context.shape[0] == 1 and context.shape[1] > 0
                     and context.shape[2] == 1024
                     and features.dtype == mod.dtype == context.dtype == torch.float32
                     and features.device.type == mod.device.type == context.device.type == "cpu")
        if supported and self._verified is None:
            self._verified = probes.verify_vertex_transforms(self.blocks[0], features, mod)
        if not supported or not self._verified:
            for block in self.blocks:
                source = block(source, mod, context)
            return source

        x = kernels.array(features, mx.float32)
        activated = kernels.array(F.silu(mod))
        null = not torch.count_nonzero(context)
        # One block at ~8k voxels uses about 460 MiB of temporary buffers.
        # Let the next block reuse them instead of repeatedly evicting and
        # reallocating them. MLX's free-buffer limit is worker-wide.
        previous_limit = mx.set_cache_limit(512 * 1024 * 1024)
        try:
            for block in self.blocks:
                x = _vertex_block(block, source, x, activated, context, null)
                mx.eval(x)
        finally:
            mx.set_cache_limit(previous_limit)
        return source.replace(kernels.tensor(x, torch.float32))


def _topology_kv(layer, context):
    k, v = layer.kv_ca(context).view(1, -1, 2, 12, 64).permute(2, 0, 3, 1, 4)
    return kernels.array(layer.norm_k_ca(k)), kernels.array(v)


def _topology_parts(projection, heads, mask=None):
    attended = mx.fast.scaled_dot_product_attention(*heads, scale=0.125, mask=mask)
    output = attended.transpose(0, 2, 1, 3).reshape(1, -1, 768)
    result, bias = kernels.projection_parts(projection, output)
    return result[0], bias


def _topology_attention(projection, heads, valid):
    mask = kernels.array(valid.view(1, 1, 1, -1), mx.bool_)
    return kernels.tensor(kernels.with_bias(_topology_parts(projection, heads, mask))[None], torch.float32)


def _topology_tokens(x, mask):
    return (x is not None and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 0 and x.shape[2] == 768
            and x.dtype == torch.float32 and x.device.type == "cpu" and mask is not None
            and mask.dtype == torch.bool and mask.shape == x.shape[:2])


def _unpadded_topology(x, c, padding, phases, context, valid):
    return (_topology_tokens(x, padding) and _topology_tokens(context, valid)
            and c.dtype == torch.float32 and c.shape == (1, 768) and c.device.type == "cpu"
            and phases is not None and phases.dtype == torch.complex64 and phases.device.type == "cpu"
            and phases.shape == (1, x.shape[1], 32) and not padding.any() and bool(valid.all()))


class TopologyBlock(nn.Module):
    """Keep T-Flow attention on Metal, preserving upstream FP32 residuals."""

    def __init__(self, layer, rotate, cache):
        super().__init__()
        self.layer = layer
        self._rotate = rotate
        self._cache = cache
        self._heads_verified = None

    def _heads(self, packed, norms, phases=None):
        if self._heads_verified:
            return kernels.metal_topology_heads(packed, norms, phases)

        reference = []
        for i, head in enumerate(kernels.tensor(packed, torch.float32).permute(1, 2, 0, 3)):
            x = head[None]
            if i < len(norms):
                x = norms[i](x)
                if phases is not None:
                    x = self._rotate(x, phases)
            reference.append(kernels.array(x))
        if self._heads_verified is None:
            if not probes.verify_heads("topology", reference, kernels.metal_topology_heads, packed, norms, phases):
                self._heads_verified = False
        return reference

    def forward(self, x, c, key_padding_mask, rope_phases, cond_emb=None, cond_mask=None):
        layer = self.layer
        if (self.training or torch.is_grad_enabled() or self._heads_verified is False
                or not _unpadded_topology(x, c, key_padding_mask, rope_phases, cond_emb, cond_mask)):
            return layer(x, c, key_padding_mask, rope_phases, cond_emb, cond_mask)

        # The upstream block zeros padded residuals. Only skip that final
        # copy for an unpadded mesh; keep both original boolean SDPA masks.
        shift, scale, gate, cross_gate, shift2, scale2, gate2 = layer.adaLN_modulation(c)[:, None].chunk(7, dim=2)
        h = layer.norm1(x) * (1 + scale) + shift
        packed = kernels.project(layer.qkv, kernels.array(h)).reshape(-1, 3, 12, 64)
        heads = self._heads(packed, (layer.norm_q, layer.norm_k), rope_phases)
        x = x + gate * _topology_attention(layer.proj_out, heads, ~key_padding_mask)

        query = kernels.project(layer.q_ca, kernels.array(layer.norm_ca(x))).reshape(-1, 1, 12, 64)
        q, = self._heads(query, (layer.norm_q_ca,))
        kv = self._cache.keys_values(layer, cond_emb)
        x = x + cross_gate * _topology_attention(layer.proj_ca_out, (q, *kv), cond_mask)
        # Only switch after both self Q/K/V and the cross query matched.
        if self._heads_verified is None:
            self._heads_verified = True
        h = layer.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * layer.mlp(h)

    def metal(self, x, activated, phases, context):
        """Single unpadded mesh, after checking both sets of attention heads."""
        layer = self.layer
        mod = kernels.project(layer.adaLN_modulation[1], activated).astype(mx.float32).reshape(7, 768)
        shift, scale, gate, cross_gate, shift2, scale2, gate2 = (mod[i] for i in range(7))
        h = kernels.flow_norm(x, 1 + scale, shift)
        packed = kernels.project(layer.qkv, h).reshape(-1, 3, 12, 64)
        heads = kernels.metal_topology_heads(packed, (layer.norm_q, layer.norm_k), phases)
        x = kernels.flow_residual(x, _topology_parts(layer.proj_out, heads), gate)

        query = kernels.project(layer.q_ca, kernels.flow_norm(x)).reshape(-1, 1, 12, 64)
        q, = kernels.metal_topology_heads(query, (layer.norm_q_ca,), None)
        kv = self._cache.keys_values(layer, context)
        x = kernels.flow_residual(x, _topology_parts(layer.proj_ca_out, (q, *kv)), cross_gate)
        h = kernels.flow_norm(x, 1 + scale2, shift2)
        return kernels.flow_residual(x, _mlp_parts(layer.mlp, h), gate2)


class TopologyFlowStack(nn.Module):
    """Keep T-Flow residuals on Metal only for verified all-valid attention."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks
        self._verified_shape = None
        self._disabled = False

    def _metal(self, x, c, rope_phases, context):
        h = kernels.array(x[0], mx.float32)
        activated = kernels.array(F.silu(c))
        phases = kernels.array(torch.view_as_real(rope_phases), mx.float32)
        for block in self.blocks:
            h = block.metal(h, activated, phases, context)
            # Limit the live graph without reading the residual back to Torch.
            mx.eval(h)
        return kernels.tensor(h[None], torch.float32)

    def _matches_reference(self, reference, x, c, rope_phases, context):
        if not all(block._heads_verified for block in self.blocks):
            return False  # The block has already reported its kernel.

        def check():
            actual = self._metal(x, c, rope_phases, context)
            return torch.equal(actual.view(torch.int32), reference.view(torch.int32))

        return _meshharbor_probe("LATO.2 topology flow stack", check)

    def forward(self, x, c, key_padding_mask, rope_phases, cond_emb=None, cond_mask=None):
        args = (c, key_padding_mask, rope_phases, cond_emb, cond_mask)
        eligible = (not self._disabled and not self.training and not torch.is_grad_enabled()
                    and _unpadded_topology(x, *args))
        if eligible:
            shape = (x.shape, cond_emb.shape)
            if self._verified_shape == shape:
                return self._metal(x, c, rope_phases, cond_emb)

        # Run the original masked path first. This also verifies each layer's
        # head transforms. Never omit masks based on a previous call's values.
        reference = x
        for block in self.blocks:
            reference = block(reference, *args)
        if eligible:
            if self._matches_reference(reference, x, c, rope_phases, cond_emb):
                self._verified_shape = shape
            else:
                self._disabled = True
        return reference


def _matches_modulation(mod, chunks):
    return (isinstance(mod, nn.Sequential) and len(mod) == 2
            and isinstance(mod[0], nn.SiLU) and not mod[0].inplace
            and isinstance(mod[1], nn.Linear) and mod[1].weight.shape == (chunks * 768, 768))


def _matches_vertex_block(block):
    if (type(block).__name__ != "ModulatedSparseTransformerCrossBlock"
            or block.share_mod or block.use_checkpoint):
        return False
    norms = (block.norm1, block.norm2, block.norm3)
    return (_matches_modulation(block.adaLN_modulation, 6)
            and all(type(norm).__name__ == "LayerNorm32" and norm.normalized_shape == (768,)
                    and norm.eps == 1e-6 for norm in norms)
            and not block.norm1.elementwise_affine and not block.norm3.elementwise_affine
            and all(p is not None and p.shape == (768,) and p.dtype == torch.float32
                    for p in (block.norm2.weight, block.norm2.bias))
            and all(isinstance(attn, VertexAttention) and attn.layer.channels == 768
                    and attn.layer.num_heads == 12 for attn in (block.self_attn, block.cross_attn))
            and block.cross_attn.layer.to_kv.in_features == 1024
            and isinstance(block.mlp.mlp, FlowMLP)
            and block.mlp.mlp[0].in_features == block.mlp.mlp[2].out_features == 768)


def _matches_topology_block(layer):
    return (type(layer).__name__ == "TopologySiTBlockFlashVarlen" and layer.with_cross_attn
            and layer.num_heads == 12 and layer.head_dim == 64 and layer._n_adaln_chunks == 7
            and hasattr(mx.fast, "metal_kernel")
            and all(type(norm).__name__ == "RMSNorm" and norm.eps == 1e-5 and norm.weight is not None
                    and norm.weight.shape == (64,) and norm.weight.dtype == torch.float32
                    for norm in (layer.norm_q, layer.norm_k, layer.norm_q_ca, layer.norm_k_ca)))


def _matches_topology_stack_block(block):
    if not isinstance(block, TopologyBlock):
        return False
    layer = block.layer
    return (_matches_modulation(layer.adaLN_modulation, 7)
            and all(type(norm) is nn.LayerNorm and norm.normalized_shape == (768,)
                    and norm.eps == 1e-6 and not norm.elementwise_affine
                    for norm in (layer.norm1, layer.norm_ca, layer.norm2))
            and isinstance(layer.mlp, FlowMLP)
            and layer.mlp[0].in_features == layer.mlp[2].out_features == 768)


def _matches_mlp(layers, approximate):
    return (isinstance(layers, nn.Sequential) and len(layers) == 3
            and isinstance(layers[0], nn.Linear) and isinstance(layers[2], nn.Linear)
            and isinstance(layers[1], nn.GELU) and layers[1].approximate == approximate)


def prepare_model(model):
    """Install only on reviewed inference layouts, after strict checkpoint loading."""
    if type(model).__name__ == "TopologyVAE":
        predictor = model.connection_predictor
        if (type(predictor).__name__ == "TopologyConnectionPredictor"
                and _matches_mlp(predictor.mlp, "none") and predictor.mlp[2].out_features == 1):
            model.connection_predictor = TopologyConnections(predictor)
        return
    vertex = type(model).__name__ == "VertexSLatFlowModel"
    if not vertex and type(model).__name__ != "TopologySiTFlow":
        return
    cache = FlowKVCache(_vertex_kv if vertex else _topology_kv)
    for index, block in enumerate(model.blocks):
        parent = block.mlp if vertex else block
        layers = parent.mlp
        if _matches_mlp(layers, "tanh"):
            parent.mlp = FlowMLP(*layers)
        if vertex:
            own, cross = block.self_attn, block.cross_attn
            if own.attn_mode == "full" and own.use_rope and own.qk_rms_norm:
                share = index == 0 and type(own.rope).__name__ == "RotaryPositionEmbedder"
                block.self_attn = VertexAttention(own, share_guidance=share)
            if cross.attn_mode == "full" and not cross.qk_rms_norm:
                block.cross_attn = VertexAttention(cross, kv_cache=cache)
        elif _matches_topology_block(block) and type(model.rope).__name__ == "RotaryPositionPhasesEmbedder":
            model.blocks[index] = TopologyBlock(block, model.rope.apply_rotary_embedding, cache)
    if isinstance(model.blocks, nn.ModuleList) and model.blocks and hasattr(mx.fast, "metal_kernel"):
        if vertex and all(_matches_vertex_block(block) for block in model.blocks):
            model.blocks = nn.ModuleList([VertexFlowStack(model.blocks)])
        elif not vertex and all(_matches_topology_stack_block(block) for block in model.blocks):
            model.blocks = nn.ModuleList([TopologyFlowStack(model.blocks)])


def conv3d(module, value):
    if module.padding_mode != "zeros":
        raise ValueError(f"Unsupported MLX Conv3d padding: {module.padding_mode}")
    kernel, bias = kernels.weights(module, (0, 2, 3, 4, 1))
    source = kernels.array(value.permute(0, 2, 3, 4, 1).contiguous())
    result = mx.conv3d(source, kernel, module.stride, module.padding, module.dilation, module.groups)
    result = result if bias is None else result + bias
    return kernels.tensor(result.transpose(0, 4, 1, 2, 3), value.dtype)


def conv_transpose3d(module, value, output_size=None):
    if output_size is not None or module.groups != 1:
        raise ValueError("Unsupported grouped or custom-size MLX ConvTranspose3d")
    kernel, bias = kernels.weights(module, (1, 2, 3, 4, 0))
    source = kernels.array(value.permute(0, 2, 3, 4, 1).contiguous())
    result = mx.conv_transpose3d(
        source, kernel, stride=module.stride, padding=module.padding,
        dilation=module.dilation, output_padding=module.output_padding,
    )
    result = result if bias is None else result + bias
    return kernels.tensor(result.transpose(0, 4, 1, 2, 3), value.dtype)


def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
    if dropout_p:
        raise ValueError("LATO.2 MLX only supports inference attention")
    if attn_mask is not None and is_causal:
        raise ValueError("Cannot combine a causal mask and an explicit mask")
    if not enable_gqa and query.shape[-3] != key.shape[-3]:
        raise ValueError("Attention heads differ without GQA")
    mask = "causal" if is_causal else None
    if attn_mask is not None:
        mask = kernels.array(attn_mask, mx.bool_ if attn_mask.dtype == torch.bool else mx.float16)
    squeeze = query.ndim == 3
    if squeeze:
        query, key, value = query[None], key[None], value[None]
    result = mx.fast.scaled_dot_product_attention(
        kernels.array(query), kernels.array(key), kernels.array(value),
        scale=query.shape[-1] ** -0.5 if scale is None else scale, mask=mask,
    )
    return kernels.tensor(result[0] if squeeze else result, query.dtype)


def flash(query, key, value, dropout_p=0.0, softmax_scale=None, causal=False):
    return attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        dropout_p=dropout_p, is_causal=causal, scale=softmax_scale,
        enable_gqa=query.shape[-2] != key.shape[-2],
    ).transpose(1, 2)


def flash_varlen(query, key, value, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                 dropout_p=0.0, softmax_scale=None, causal=False):
    queries, keys = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    if len(queries) != len(keys):
        raise ValueError("Attention batch offsets differ")
    chunks = []
    for index, (start, end) in enumerate(zip(queries[:-1], queries[1:])):
        key_start, key_end = keys[index:index + 2]
        if end == start or key_end == key_start:
            chunks.append(query.new_zeros((end - start, query.shape[-2], value.shape[-1])))
        else:
            chunks.append(flash(
                query[None, start:end], key[None, key_start:key_end], value[None, key_start:key_end],
                dropout_p, softmax_scale, causal,
            )[0])
    return torch.cat(chunks, dim=0)


def flash_module():
    module = types.ModuleType("flash_attn")
    module.flash_attn_func = flash
    module.flash_attn_varlen_func = flash_varlen
    module.flash_attn_qkvpacked_func = lambda qkv, *args, **kwargs: flash(
        *qkv.unbind(dim=-3), *args, **kwargs,
    )
    module.flash_attn_varlen_qkvpacked_func = lambda qkv, offsets, length, *args, **kwargs: flash_varlen(
        *qkv.unbind(dim=-3), offsets, offsets, length, length, *args, **kwargs,
    )
    module.flash_attn_varlen_kvpacked_func = lambda query, kv, *args, **kwargs: flash_varlen(
        query, *kv.unbind(dim=-3), *args, **kwargs,
    )
    return module


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None, voxel_num=None, indice_dict=None):
        self._features = features
        self.indices = indices
        self.spatial_shape = spatial_shape
        self.batch_size = batch_size
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark = False
        self.benchmark_record = None
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = None
        self.int8_scale = None

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def replace_feature(self, value):
        return SparseConvTensor(
            value, self.indices, self.spatial_shape, self.batch_size,
            self.grid, self.voxel_num, self.indice_dict,
        )


def neighbours(coordinates, kernel, dilation):
    spatial = coordinates[:, 1:].astype(np.int64)
    radius = (kernel // 2) * dilation
    span = spatial.max(axis=0) + radius * 2 + 1
    stride = np.array([span[1] * span[2], span[2], 1], dtype=np.int64)
    hashes = (spatial + radius) @ stride + coordinates[:, 0] * span.prod()
    order = np.argsort(hashes)
    sorted_hashes = hashes[order]
    if np.any(sorted_hashes[1:] == sorted_hashes[:-1]):
        raise ValueError("Duplicate sites in sparse convolution")
    offsets = np.array(list(itertools.product(range(-radius, radius + 1, dilation), repeat=3)))
    indices = np.empty((len(spatial), len(offsets)), dtype=np.int32)
    for tap, offset in enumerate(offsets @ stride):
        candidates = hashes + offset
        found = np.searchsorted(sorted_hashes, candidates).clip(max=len(spatial) - 1)
        indices[:, tap] = np.where(sorted_hashes[found] == candidates, order[found], len(spatial))
    return indices


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, bias=True, indice_key=None, algo=None):
        super().__init__()
        if kernel_size not in (1, 3) or not isinstance(dilation, int) or dilation < 1:
            raise ValueError("LATO.2 MLX supports only 1³ and 3³ submanifold convolution")
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.weight = nn.Parameter(torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

    def forward(self, source):
        features = source.features
        kernel, bias = kernels.weights(self)
        packed = kernels.array(features)
        if self.kernel_size == 1:
            # spconv 2.3.8 (FILTER_HWIO=False) views the 1³ KRSC buffer
            # as [in, out] without transposing it for the non-int8 fast path.
            result = packed @ kernel.reshape(-1, self.out_channels)
            return source.replace_feature(kernels.tensor(result if bias is None else result + bias, features.dtype))
        kernel = kernel.reshape(self.out_channels, -1).T
        coords = source.indices
        memo = (self.kernel_size, self.dilation)
        cached = source.indice_dict.get(memo)
        if cached is None or cached[0] is not coords:
            if len(coords) > 1_500_000:
                raise ValueError("LATO.2 sparse convolution exceeds its working-set limit")
            cached = (coords, neighbours(coords.cpu().numpy(), self.kernel_size, self.dilation))
            source.indice_dict[memo] = cached
        packed = mx.concatenate((packed, mx.zeros((1, features.shape[1]), dtype=packed.dtype)))
        step = max(1, 8_000_000 // kernel.shape[0])
        output = []
        for start in range(0, len(coords), step):
            indices = cached[1][start:start + step]
            values = mx.take(packed, mx.array(indices), axis=0).reshape(len(indices), -1)
            result = values @ kernel
            output.append(kernels.tensor(result if bias is None else result + bias, features.dtype))
        return source.replace_feature(torch.cat(output, dim=0))


class UnsupportedSparseConv(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise ValueError("Unexpected strided/inverse sparse convolution in the pinned LATO.2 model")


def scatter_mean(value, index, out, dim=-1):
    counts = torch.zeros_like(out)
    out.scatter_add_(dim, index.expand_as(value), value)
    counts.scatter_add_(dim, index.expand_as(value), torch.ones_like(value))
    return out / counts.clamp(min=1)


def check_finite(stage, value):
    """Stop if a stage's result left the FP16 range used for Metal inputs.

    The decoders compare scores with a threshold. NaN fails every comparison,
    so without this check an overflow drops vertices or edges silently.
    """
    if not torch.isfinite(value).all():
        raise RuntimeError(
            f"LATO.2 {stage} produced NaN or infinite values. A value probably exceeded the "
            "half-precision range used on Metal. No mesh was saved; another seed may avoid this."
        )


def _checked_stage(function, stage):
    @functools.wraps(function)
    def checked(*args, **kwargs):
        result = function(*args, **kwargs)
        check_finite(stage, getattr(result, "feats", result))
        return result

    return checked


def install_stage_checks():
    """Check each stage's result once. Import the upstream models before this."""
    from models import background_remover, dino_encoder, flow_sampler, offset_head
    from models import topo_autoencoder, trellis_ss, vertex_autoencoder, voxel_encoder

    for owner, method, stage in (
        (dino_encoder.DinoV2Encoder, "forward", "image conditioning"),
        (trellis_ss.SSFlowEulerSampler, "sample", "sparse structure flow"),
        (trellis_ss.SparseStructureDecoder, "forward", "sparse structure decoder"),
        (flow_sampler.VertFlowEulerCfgSampler, "sample", "vertex flow"),
        # The heads that prune voxels at each decoder level, before the threshold.
        (vertex_autoencoder.SparseOccHead, "forward", "vertex decoder"),
        (offset_head.OffsetHead, "forward", "vertex offset head"),
        (voxel_encoder.VoxelFieldConditioner, "forward", "voxel conditioning"),
        (flow_sampler.TopoFlowEulerSampler, "sample", "topology flow"),
        # Upstream returns only the accepted edges, so check each score chunk.
        (topo_autoencoder.TopologyConnectionPredictor, "forward", "topology decoder"),
        (TopologyConnections, "forward", "topology decoder"),
    ):
        setattr(owner, method, _checked_stage(getattr(owner, method), stage))

    remover = background_remover.BackgroundRemover
    original = remover.__init__

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        # Only the last of BiRefNet's outputs becomes the alpha matte.
        self.model.register_forward_hook(
            lambda module, inputs, outputs: check_finite("background removal", outputs[-1]))

    remover.__init__ = initialize


def install():
    if not mx.metal.is_available():
        raise RuntimeError("LATO.2 MLX requires Apple Silicon with Metal")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(128 * 1024 * 1024)
    nn.Linear.forward = linear
    nn.Conv3d.forward = conv3d
    nn.ConvTranspose3d.forward = conv_transpose3d
    F.scaled_dot_product_attention = attention
    flash_ext = flash_module()
    spconv, pytorch = types.ModuleType("spconv"), types.ModuleType("spconv.pytorch")
    spconv.pytorch = pytorch
    pytorch.SparseConvTensor = SparseConvTensor
    pytorch.SubMConv3d = SubMConv3d
    pytorch.SparseConv3d = pytorch.SparseInverseConv3d = UnsupportedSparseConv
    pytorch.ConvAlgo = types.SimpleNamespace(Native="native", MaskImplicitGemm="implicit")
    scatter = types.ModuleType("torch_scatter")
    scatter.scatter_mean = scatter_mean
    sys.modules.update({
        "flash_attn": flash_ext, "spconv": spconv,
        "spconv.pytorch": pytorch, "torch_scatter": scatter,
    })
