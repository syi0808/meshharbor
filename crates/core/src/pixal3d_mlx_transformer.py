# The pinned flow packs [token, qkv, head, channel]. A SIMD group owns a
# 128-channel head; each lane normalizes and rotates two adjacent pairs.
# Keep separate products and the pinned reduction order: CFG amplifies drift.
_MESHHARBOR_QK = r"""
{
    #pragma clang fp contract(off) reassociate(off)
    const uint i = thread_position_in_grid.x;
    const uint token = i / (12 * 32);
    const uint head = (i / 32) % 12;
    const uint col = (i % 32) * 4;
    const uint channel = head * 128 + col;
    const float4 rot = *reinterpret_cast<const device float4*>(rope + token * 128 + col);

    for (uint part = 0; part < 2; part++) {
        const uint offset = (token * 3 + part) * 1536 + channel;
        const float4 x = *reinterpret_cast<const device float4*>(qkv + offset);
        const float4 squares = x * x;
        const float sum = simd_sum(squares.x + squares.y + squares.z + squares.w);
        const float norm = sqrt(sum + 1e-12f);
        const device float* gamma = part == 0 ? qscale : kscale;
        const float4 weight = *reinterpret_cast<const device float4*>(gamma + channel);
        const float4 y = (x / norm) * weight * 11.313708498984761f;  // sqrt(128)
        const float4 u = y.xxzz * rot;
        const float4 v = y.yyww * rot.yxwz;
        device float* dst = part == 0 ? query : key;
        *reinterpret_cast<device float4*>(dst + token * 1536 + channel) =
            float4(u.x - v.x, u.y + v.y, u.z - v.z, u.w + v.w);
    }
}
"""


def _meshharbor_qk_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="meshharbor_flow_qk", input_names=["qkv", "qscale", "kscale", "rope"],
        output_names=["query", "key"], source=_MESHHARBOR_QK,
    )


def _meshharbor_accelerate(model, args, metadata, stage):
    """Install per-sampler wrappers only after loading and casting the weights."""
    import mlx.core as mx
    import mlx.nn as nn
    from pixalmlx.modules.attention import scaled_dot_product_attention
    from pixalmlx.modules.rope import apply_rope

    metric = stage + "_fused_qk"
    metadata[metric] = False
    if stage == "ss":
        metadata["ss_paired_ffn"] = False
    if (not args.compile_transformer or args.quantize or model.compute_dtype is not None
            or model.num_heads != 12 or model.model_channels != 1536
            or not mx.metal.is_available() or not hasattr(mx.fast, "metal_kernel")):
        return

    # One shape per flow. Verify both rotated tensors against the pinned
    # operators on its first real projection, before any accelerated SDPA.
    verified = None
    kernel = None

    class FlowAttention(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original

        def __call__(self, x, rope_phases):
            nonlocal verified
            layer = self.original
            n = x.shape[0]
            if (verified is False or not 1 <= n <= 4096 or x.shape != (n, 1536)
                    or x.dtype != mx.float32 or rope_phases is None
                    or rope_phases.shape != (n, 64, 2) or rope_phases.dtype != mx.float32):
                return layer(x, rope_phases=rope_phases)

            packed = layer.to_qkv(x).reshape(n, 3, 12, 128)
            qnorm, knorm = layer.q_rms_norm, layer.k_rms_norm
            if (packed.dtype != mx.float32 or qnorm.gamma.shape != (12, 128)
                    or knorm.gamma.shape != (12, 128)):
                return layer(x, rope_phases=rope_phases)

            def fuse():
                nonlocal kernel
                if kernel is None:
                    kernel = _meshharbor_qk_kernel()
                return kernel(
                    inputs=[packed, qnorm.gamma.astype(mx.float32), knorm.gamma.astype(mx.float32), rope_phases],
                    grid=(n * 12 * 32, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(n, 12, 128)] * 2, output_dtypes=[mx.float32] * 2,
                )

            def check():
                fused = fuse()
                matches = all(
                    mx.array_equal(value.view(mx.uint32),
                                   apply_rope(norm(packed[:, i]), rope_phases).view(mx.uint32)).item()
                    for i, (value, norm) in enumerate(zip(fused, (qnorm, knorm), strict=True))
                )
                return fused if matches else None

            if verified:
                heads = fuse()
            else:
                heads = _meshharbor_probe(f"Pixal3D {stage} Q/K kernel", check)
                verified = metadata[metric] = bool(heads)
                if not verified:
                    return layer(x, rope_phases=rope_phases)
            q, k = heads

            attended = scaled_dot_product_attention(
                *(value[None].transpose(0, 2, 1, 3) for value in (q, k, packed[:, 2])))
            return layer.to_out(attended.transpose(0, 2, 1, 3).reshape(n, 1536))

    for block in model.blocks:
        block.self_attn = FlowAttention(block.self_attn)

    if stage == "ss" and args.ffn_chunk_size == 2048 and hasattr(mx, "async_eval"):
        _meshharbor_pair_structure_ffn(model)
        metadata["ss_paired_ffn"] = True


def _meshharbor_pair_structure_ffn(model):
    """Submit two 2,048-row chunks, then synchronize at the block boundary."""
    import mlx.core as mx
    import mlx.nn as nn
    from pixalmlx.models.sparse_structure_flow import FeedForward

    class PairedFeedForward(FeedForward):
        def __init__(self, original):
            # Reuse the loaded layers. The sampler sets chunk_size and
            # selective_compile on this instance before the first forward.
            nn.Module.__init__(self)
            self.mlp_0, self.mlp_2 = original.mlp_0, original.mlp_2
            self.chunk_size = original.chunk_size
            self.selective_compile = original.selective_compile

        def __call__(self, x):
            if x.ndim != 2 or self.chunk_size != 2048 or x.shape[0] != 4096:
                return super().__call__(x)
            first = self._chunk(x[:2048])
            mx.async_eval(first)
            second = self._chunk(x[2048:])
            mx.async_eval(second)
            return mx.concatenate([first, second], axis=0)

    # The original flow waits every other block. Never leave the asynchronous
    # chunks of more than one block in flight.
    model.eval_every = 1
    for block in model.blocks:
        block.mlp = PairedFeedForward(block.mlp)
