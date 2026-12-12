import itertools
import types
import sys
from functools import lru_cache

import mlx.core as mx
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def array(tensor, dtype=mx.float16):
    value = tensor.detach().cpu()
    if value.dtype == torch.bfloat16:
        value = value.float()
    # Q/K/V are typically interleaved strided views. Pack large projections
    # with Torch rather than doing a strided element-wise import in MLX.
    if value.ndim >= 3 and value.stride(-1) == 1 and value.numel() >= 65536:
        value = value.contiguous()
    return mx.array(value.numpy(), dtype=dtype)


def tensor(value, dtype):
    if value.dtype == mx.bfloat16:
        value = value.astype(mx.float32)
    # Borrow for the conversion, then return an independent Torch buffer.
    return torch.from_numpy(np.asarray(value)).to(dtype=dtype, copy=True)


def weights(module, permutation=None):
    cached = getattr(module, "_meshharbor_mlx_weights", None)
    if cached is None:
        weight = module.weight if permutation is None else module.weight.permute(*permutation)
        kernel = array(weight.contiguous())
        bias = None if module.bias is None else array(module.bias)
        if bias is None:
            mx.eval(kernel)
        else:
            mx.eval(kernel, bias)
        cached = module._meshharbor_mlx_weights = (kernel, bias)
    return cached


def _project(module, value):
    kernel, bias = weights(module)
    result = value @ kernel.T
    return result if bias is None else result + bias


def linear(module, value):
    return tensor(_project(module, array(value)), value.dtype)


@lru_cache(maxsize=2)
def _gelu_table(approximate):
    # The hybrid worker rounds both linear outputs and inputs to FP16. All
    # 65,536 possible hidden values fit in a 128 KiB table. Use Torch's own
    # FP32 GELU and the same MLX import rounding for each activation mode.
    values = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.float16))
    table = array(F.gelu(values.float(), approximate=approximate))
    mx.eval(table)
    return table


def _gelu_mlp(layers, value):
    hidden = _project(layers[0], value)
    activated = mx.take(_gelu_table(layers[1].approximate), hidden.view(mx.uint16))
    return tensor(_project(layers[2], activated), torch.float32)


class FlowMLP(nn.Sequential):
    """Keep the expanded hidden layer on Metal across both projections."""

    def forward(self, source):
        dense = torch.is_tensor(source)
        x = source if dense else source.feats
        if self.training or torch.is_grad_enabled() or x.dtype != torch.float32:
            return super().forward(source)
        result = _gelu_mlp(self, array(x))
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
        u, v = array(vert_feat_u), array(vert_feat_v)
        layers = self.predictor.mlp
        uv = _gelu_mlp(layers, mx.concatenate((u, v), axis=-1))
        vu = _gelu_mlp(layers, mx.concatenate((v, u), axis=-1))
        # Keep the original FP32 symmetrization before the decoder thresholds edges.
        return ((uv + vu) / 2.0).squeeze(-1)


class VertexAttention(nn.Module):
    """The pinned single-mesh V-Flow uses full attention and no padding."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self._null_shape = None

    def forward(self, source, context=None):
        layer = self.layer
        x = source.feats
        if (self.training or torch.is_grad_enabled() or source.shape[0] != 1
                or x.dtype != torch.float32 or not len(x)
                or (context is not None and (context.ndim != 3 or context.shape[0] != 1
                                            or context.dtype != torch.float32))):
            return layer(source, context)

        heads = layer.num_heads
        width = layer.channels // heads
        # CFG's negative context is all zeros. Every projected key/value is
        # identical, so the attention result is independent of the queries.
        # Use an actual full-size evaluation to retain Metal's rounding.
        null = context is not None and context.shape[1] and not torch.count_nonzero(context)
        if null and self._null_shape == (x.shape, context.shape):
            return source.replace(self._null_row.expand_as(x).clone())
        if context is None:
            # Only Q and K need CPU rotary embedding and normalization. Keep
            # the original FP16 V projection on Metal until attention.
            packed = _project(layer.to_qkv, array(x)).reshape(len(x), 3, heads, width)
            q, k = tensor(packed[:, :2], x.dtype).unbind(1)
            v = packed[:, 2]
            q, k = layer.rope(q, k, source.coords[:, 1:])
            q = array(layer.q_rms_norm(q))
            k = array(layer.k_rms_norm(k))
        else:
            q = _project(layer.to_q, array(x)).reshape(len(x), heads, width)
            kv = _project(layer.to_kv, array(context)).reshape(-1, 2, heads, width)
            k, v = kv[:, 0], kv[:, 1]
        attended = mx.fast.scaled_dot_product_attention(
            *(mx.contiguous(item.transpose(1, 0, 2)[None]) for item in (q, k, v)),
            scale=width ** -0.5,
        )
        output = attended[0].transpose(1, 0, 2).reshape(len(x), layer.channels)
        result = tensor(_project(layer.to_out, output), x.dtype)
        if null and torch.equal(result, result[:1].expand_as(result)):
            self._null_row = result[:1].clone()
            self._null_shape = (x.shape, context.shape)
        return source.replace(result)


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
    for block in model.blocks:
        parent = block.mlp if vertex else block
        layers = parent.mlp
        if _matches_mlp(layers, "tanh"):
            parent.mlp = FlowMLP(*layers)
        if vertex:
            own, cross = block.self_attn, block.cross_attn
            if own.attn_mode == "full" and own.use_rope and own.qk_rms_norm:
                block.self_attn = VertexAttention(own)
            if cross.attn_mode == "full" and not cross.qk_rms_norm:
                block.cross_attn = VertexAttention(cross)


def conv3d(module, value):
    if module.padding_mode != "zeros":
        raise ValueError(f"Unsupported MLX Conv3d padding: {module.padding_mode}")
    kernel, bias = weights(module, (0, 2, 3, 4, 1))
    source = array(value.permute(0, 2, 3, 4, 1).contiguous())
    result = mx.conv3d(source, kernel, module.stride, module.padding, module.dilation, module.groups)
    result = result if bias is None else result + bias
    return tensor(result.transpose(0, 4, 1, 2, 3), value.dtype)


def conv_transpose3d(module, value, output_size=None):
    if output_size is not None or module.groups != 1:
        raise ValueError("Unsupported grouped or custom-size MLX ConvTranspose3d")
    kernel, bias = weights(module, (1, 2, 3, 4, 0))
    source = array(value.permute(0, 2, 3, 4, 1).contiguous())
    result = mx.conv_transpose3d(
        source, kernel, stride=module.stride, padding=module.padding,
        dilation=module.dilation, output_padding=module.output_padding,
    )
    result = result if bias is None else result + bias
    return tensor(result.transpose(0, 4, 1, 2, 3), value.dtype)


def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
    if dropout_p:
        raise ValueError("LATO.2 MLX only supports inference attention")
    if attn_mask is not None and is_causal:
        raise ValueError("Cannot combine a causal mask and an explicit mask")
    if not enable_gqa and query.shape[-3] != key.shape[-3]:
        raise ValueError("Attention heads differ without GQA")
    mask = "causal" if is_causal else None
    if attn_mask is not None:
        mask = array(attn_mask, mx.bool_ if attn_mask.dtype == torch.bool else mx.float16)
    squeeze = query.ndim == 3
    if squeeze:
        query, key, value = query[None], key[None], value[None]
    result = mx.fast.scaled_dot_product_attention(
        array(query), array(key), array(value), scale=query.shape[-1] ** -0.5 if scale is None else scale, mask=mask,
    )
    return tensor(result[0] if squeeze else result, query.dtype)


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
        kernel, bias = weights(self)
        packed = array(features)
        if self.kernel_size == 1:
            # spconv 2.3.8 (FILTER_HWIO=False) views the 1³ KRSC buffer
            # as [in, out] without transposing it for the non-int8 fast path.
            result = packed @ kernel.reshape(-1, self.out_channels)
            return source.replace_feature(tensor(result if bias is None else result + bias, features.dtype))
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
            output.append(tensor(result if bias is None else result + bias, features.dtype))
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
