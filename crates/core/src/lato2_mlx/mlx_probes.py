"""First-use checks that compare each Metal kernel with its reference, bit for bit.

A failed check reports the kernel once and keeps the caller on its reference path.
"""
from functools import lru_cache

import mlx.core as mx

import mlx_kernels as kernels
from mlx_fallback import _meshharbor_probe


@lru_cache(maxsize=1)
def bias_gelu_kernel():
    if not hasattr(mx.fast, "metal_kernel"):
        return None

    def check():
        kernel = kernels.build_bias_gelu_kernel()
        # Check every half input bit pattern once per worker, including
        # subnormals and signed zero, before using Metal's half addition.
        values = mx.arange(65536).astype(mx.uint16).view(mx.float16).reshape(256, 256)
        bias = mx.tile(mx.array([-0.0, 1e-6, -0.25, 1.0], mx.float16), 64)
        table = kernels.gelu_table("tanh")
        expected = mx.take(table, (values + bias).view(mx.uint16))
        actual = kernels.metal_bias_gelu(kernel, values, bias, table)
        matches = mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
        return kernel if matches else None

    return _meshharbor_probe("LATO.2 bias and GELU kernel", check) or None


def verify_heads(name, reference, fused, *args):
    # Check the first real projection before trusting this Torch/MLX/Metal
    # combination. Compare storage bits, including the sign of zero.
    def check():
        heads = fused(*args)
        return all(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
                   for a, b in zip(heads, reference, strict=True))

    return _meshharbor_probe(f"LATO.2 {name} attention heads kernel", check)


def verify_vertex_transforms(block, features, mod):
    # Exercise both kinds of affine transform and an FP32 residual on real
    # rows without running attention twice or disturbing either CFG cache.
    shift, scale, gate = block.adaLN_modulation(mod).chunk(6, dim=1)[:3]
    expected = (block.norm1(features) * (1 + scale) + shift).half()
    # Use the real modulation rows as a test bias and cached offset.
    residual = features + (expected + shift.half()).float() * gate + scale
    affine = block.norm2(residual).half()

    def check():
        x = kernels.array(features, mx.float32)
        h = kernels.flow_norm(x, kernels.array(1 + scale, mx.float32), kernels.array(shift, mx.float32))
        y = kernels.flow_residual(x, (h, kernels.array(shift[0])), kernels.array(gate[0], mx.float32),
                                  kernels.array(scale[0], mx.float32))
        z = kernels.vertex_cross_input(block, y)
        return all(mx.array_equal(actual.view(bits), kernels.array(ref, actual.dtype).view(bits)).item()
                   for actual, ref, bits in ((h, expected, mx.uint16), (y, residual, mx.uint32),
                                             (z, affine, mx.uint16)))

    return _meshharbor_probe("LATO.2 vertex flow stack", check)
