"""Torch/MLX conversion and the Metal kernels used by the LATO.2 worker."""
from functools import lru_cache

import mlx.core as mx
import numpy as np
import torch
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


def projection_parts(module, value):
    # Keep the FP16 matrix product separate from its bias. The flow stacks
    # can add the bias in the same pass as the FP32 residual update.
    kernel, bias = weights(module)
    return value @ kernel.T, bias


def with_bias(projection):
    result, bias = projection
    return result if bias is None else result + bias


def project(module, value):
    return with_bias(projection_parts(module, value))


@lru_cache(maxsize=2)
def gelu_table(approximate):
    # The hybrid worker rounds both linear outputs and inputs to FP16. All
    # 65,536 possible hidden values fit in a 128 KiB table. Use Torch's own
    # FP32 GELU and the same MLX import rounding for each activation mode.
    values = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.float16))
    table = array(F.gelu(values.float(), approximate=approximate))
    mx.eval(table)
    return table


def build_bias_gelu_kernel():
    # Keep matmul's FP16 rounding *before* the bias. Only fuse the two
    # elementwise passes over the expanded hidden layer, not the GEMM.
    return mx.fast.metal_kernel(
        name="meshharbor_lato2_bias_gelu",
        input_names=["hidden", "bias", "table"],
        output_names=["activated"],
        source=r"""
        const uint i = thread_position_in_grid.x;
        const uint col = i % (bias_shape[0] / 4);
        const half4 x = reinterpret_cast<const device half4*>(hidden)[i];
        const half4 b = reinterpret_cast<const device half4*>(bias)[col];
        const ushort4 bits = as_type<ushort4>(x + b);
        reinterpret_cast<device half4*>(activated)[i] =
            half4(table[bits.x], table[bits.y], table[bits.z], table[bits.w]);
        """,
    )


def metal_bias_gelu(kernel, hidden, bias, table):
    result, = kernel(
        inputs=[hidden, bias, table],
        grid=(hidden.size // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[hidden.shape], output_dtypes=[mx.float16],
    )
    return result


@lru_cache(maxsize=1)
def _vertex_heads_kernel():
    # One thread rotates and normalizes a whole 64-channel Q or K head.
    # Match the pinned Arm CPU path: complex multiply with one fused product,
    # four independent sums of squares, then a left-to-right reduction.
    return mx.fast.metal_kernel(
        name="meshharbor_lato2_vertex_heads",
        input_names=["qkv", "phases", "qscale", "kscale", "bias"],
        output_names=["query", "key", "value"],
        source=r"""
        {
            #pragma clang fp contract(off) reassociate(off)
            const uint row = thread_position_in_grid.x;
            const uint token = row / 24;
            const uint head = row % 12;
            const uint part = (row / 12) % 2;
            const uint channel = (part * 12 + head) * 64;
            const uint src = token * 2304 + channel;
            const uint dst = (head * qkv_shape[0] + token) * 64;
            const device half4* input = reinterpret_cast<const device half4*>(qkv + src);
            const device float4* phase = reinterpret_cast<const device float4*>(phases + token * 64);
            float4 rotated[16];
            float4 sums = 0;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                // Keep the two original FP16 roundings: GEMM, then bias.
                half4 projected = input[i];
                if constexpr (HasBias) {
                    projected += reinterpret_cast<const device half4*>(bias + channel)[i];
                }
                const float4 x = float4(projected);
                const float4 p = phase[i];
                const float4 rhs = x.yyww * p.yxwz;
                rotated[i] = fma(x.xxzz, p, float4(-rhs.x, rhs.y, -rhs.z, rhs.w));
                sums += rotated[i] * rotated[i];
            }
            const float norm = max(metal::precise::sqrt(sums.x + sums.y + sums.z + sums.w), 1e-12f);
            const device float* gamma = part == 0 ? qscale : kscale;
            const device float4* weight = reinterpret_cast<const device float4*>(gamma + head * 64);
            device half4* out = reinterpret_cast<device half4*>((part == 0 ? query : key) + dst);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                out[i] = half4((rotated[i] / norm) * weight[i] * 8.0f);
            }
            // The Q thread also packs V, which has no rotation or RMS norm.
            if (part == 0) {
                const device half4* v = reinterpret_cast<const device half4*>(qkv + src + 2 * 12 * 64);
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    half4 projected = v[i];
                    if constexpr (HasBias) {
                        projected += reinterpret_cast<const device half4*>(bias + channel + 1536)[i];
                    }
                    reinterpret_cast<device half4*>(value + dst)[i] = projected;
                }
            }
        }
        """,
    )


def _vertex_phases(source, rope):
    # The sparse tensor shares this cache across blocks and denoising steps.
    coords = source.coords[:, 1:]
    key = "meshharbor_vertex_phases"
    cached = source.get_spatial_cache(key)
    if cached is not None and torch.equal(cached[0], coords) and torch.equal(cached[1], rope.freqs):
        return cached[2]
    phases = rope._get_phases(coords.reshape(-1)).reshape(len(coords), 30)
    # Ten complex pairs per axis; the remaining two pairs use identity rotation.
    phases = array(torch.view_as_real(F.pad(phases, (0, 2), value=1.0)), mx.float32)
    source.register_spatial_cache(key, (coords.clone(), rope.freqs.clone(), phases))
    return phases


def attention_layout(*heads):
    return tuple(mx.contiguous(item.transpose(1, 0, 2)[None]) for item in heads)


def metal_vertex_heads(layer, source, packed, bias):
    phases = _vertex_phases(source, layer.rope)
    scales = [array(norm.gamma, mx.float32) for norm in (layer.q_rms_norm, layer.k_rms_norm)]
    return _vertex_heads_kernel()(
        inputs=[packed, phases, *scales, packed if bias is None else bias],
        template=[("HasBias", bias is not None)],
        grid=(len(packed) * 24, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 12, len(packed), 64)] * 3, output_dtypes=[mx.float16] * 3,
    )


@lru_cache(maxsize=1)
def _flow_norm_kernel():
    # Match Torch's Arm FP32 rowwise moments, not just the LayerNorm formula.
    # Changing the reduction order can move the next projection by one half ULP.
    return mx.fast.metal_kernel(
        name="meshharbor_lato2_flow_norm",
        input_names=["features", "alpha", "beta"],
        output_names=["result"],
        source=r"""
        {
            #pragma clang fp contract(off) reassociate(off)
            const uint t = thread_position_in_threadgroup.x;
            const uint start = threadgroup_position_in_grid.x * 768;
            // Twelve chunks of sixteen float4s. One thread per chunk and lane.
            const uint offset = start + (t / 4) * 64 + (t % 4);
            float mean = 0, m2 = 0;
            if (t < 48) {
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    const float x = features[offset + i * 4];
                    const float delta = x - mean;
                    mean = fma(delta, 1.f / float(i + 1), mean);
                    m2 = fma(delta, x - mean, m2);
                }
            }
            // Merge equal-sized Welford states: eight chunks in the first
            // SIMD group, four in the second. Keep the four lanes separate.
            #pragma unroll
            for (ushort stride = 4; stride <= 16; stride *= 2) {
                if (stride < 16 || t < 32) {
                    const float d = simd_shuffle_xor(mean, stride) - mean;
                    mean += d * .5f;
                    m2 = fma(d * float(stride * 4), d * .5f, m2 + simd_shuffle_xor(m2, stride));
                }
            }
            threadgroup float2 groups[8];
            threadgroup float2 stats;
            if (t % 32 < 4) groups[t / 32 * 4 + t % 4] = float2(mean, m2);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                // Merge 64 + 128 samples (tail first), then fold lanes serially.
                float avg = 0, sum = 0;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const float2 tail = groups[i + 4], head = groups[i];
                    const float d = head.x - tail.x;
                    const float adj = d * (2.f / 3.f);
                    const float lane_mean = tail.x + adj;
                    const float lane_m2 = fma(64.f * d, adj, tail.y + head.y);
                    const float delta = lane_mean - avg;
                    const float factor = 1.f / float(i + 1);
                    avg = fma(factor, delta, avg);
                    sum += fma(delta * delta * factor, float(i * 192), lane_m2);
                }
                const float variance = metal::precise::divide(sum, 768.f);
                stats = float2(avg, 1.f / metal::precise::sqrt(variance + 1e-6f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 12; ++i) {
                const uint ch = t + i * 64;
                const float v = (features[start + ch] - stats.x) * stats.y;
                result[start + ch] = half(Affine ? v * alpha[ch] + beta[ch] : v);
            }
        }
        """,
    )


def flow_norm(x, scale=None, shift=None):
    # T-Flow's cross query has no affine transform. Reuse x for the two
    # unused arguments instead of allocating identity weights and zeros.
    affine = scale is not None
    result, = _flow_norm_kernel()(
        inputs=[x, scale, shift] if affine else [x, x, x],
        template=[("Affine", affine)],
        grid=(len(x) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.float16],
    )
    return result


@mx.compile
def flow_residual(x, projection, gate=None, offset=None):
    # Round the bias sum to FP16 *before* the FP32 multiply. The optional
    # cached null attention row must be added after the self residual.
    update = with_bias(projection).astype(mx.float32)
    result = x + (update if gate is None else update * gate)
    return result if offset is None else result + offset


def vertex_cross_input(block, x):
    return flow_norm(x, array(block.norm2.weight, mx.float32), array(block.norm2.bias, mx.float32))


@lru_cache(maxsize=1)
def _topology_heads_kernel():
    # Unlike V-Flow, T-Flow normalizes before rotation. Match Torch's Arm
    # mean of 64 squares: 16 lanes, reduced to four lanes, then to a scalar.
    return mx.fast.metal_kernel(
        name="meshharbor_lato2_topology_heads",
        input_names=["packed", "phases", "qscale", "kscale"],
        output_names=["heads"],
        source=r"""
        {
            #pragma clang fp contract(off) reassociate(off)
            const uint row = thread_position_in_grid.x;
            const uint tokens = packed_shape[0];
            const uint parts = packed_shape[1];
            const uint token = row / (12 * parts);
            const uint head = row % 12;
            const uint part = (row / 12) % parts;
            const uint dst = ((part * 12 + head) * tokens + token) * 64;
            const device half4* input = reinterpret_cast<const device half4*>(packed + row * 64);
            device half4* out = reinterpret_cast<device half4*>(heads + dst);
            if (part == 2) {
                #pragma unroll
                for (uint i = 0; i < 16; ++i) out[i] = input[i];
                return;
            }
            float4 sums[4] = {};
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                const float4 x = float4(input[i]);
                sums[i % 4] += x * x;
            }
            const float4 s = sums[0] + sums[1] + sums[2] + sums[3];
            const float inv = 1.f / metal::precise::sqrt((s.x + s.y + s.z + s.w) / 64.f + 1e-5f);
            const device float4* weight = reinterpret_cast<const device float4*>(part == 0 ? qscale : kscale);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                float4 x = (float4(input[i]) * inv) * weight[i];
                if (parts == 3) {
                    const float4 p = reinterpret_cast<const device float4*>(phases + token * 64)[i];
                    const float4 rhs = x.yyww * p.yxwz;
                    x = fma(x.xxzz, p, float4(-rhs.x, rhs.y, -rhs.z, rhs.w));
                }
                out[i] = half4(x);
            }
        }
        """,
    )


def metal_topology_heads(packed, norms, phases):
    # Cross-attention only needs Q: the kernel never reads phases or K
    # weights for this layout, so alias the unused buffers to the Q scale.
    n, parts = packed.shape[:2]
    qscale = array(norms[0].weight, mx.float32)
    if parts == 3:
        kscale = array(norms[1].weight, mx.float32)
        rotation = array(torch.view_as_real(phases), mx.float32) if torch.is_tensor(phases) else phases
    else:
        kscale = rotation = qscale
    heads, = _topology_heads_kernel()(
        inputs=[packed, rotation, qscale, kscale],
        grid=(n * parts * 12, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(parts, 1, 12, n, 64)], output_dtypes=[mx.float16],
    )
    return tuple(heads[i] for i in range(parts))
