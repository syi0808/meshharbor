"""Array operations of the models in MLX."""

import gc

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DTYPES = {"float32": mx.float32, "float16": mx.float16}


class MlxOps:
    # Points whose value is computed at once.
    points = 1 << 16

    def load(self, path):
        return mx.load(str(path))

    def array(self, values):
        return mx.array(values)

    def numpy(self, x):
        return np.array(x)

    def cast(self, x, dtype):
        return x.astype(DTYPES[dtype])

    def compile(self, function):
        return mx.compile(function)

    def finish(self, *arrays):
        """Compute pending work now, so that its inputs can be freed."""
        mx.eval(*arrays)

    def release(self):
        # Compiled networks refer to themselves, so counting references does not free them.
        gc.collect()
        mx.clear_cache()

    def linear(self, x, weight, bias=None):
        return x @ weight.T if bias is None else mx.addmm(bias, x, weight.T)

    def layer_norm(self, x, weight, bias, eps):
        return mx.fast.layer_norm(x.astype(mx.float32), weight, bias, eps).astype(x.dtype)

    def rms_norm(self, x, weight, eps):
        return mx.fast.rms_norm(x.astype(mx.float32), weight, eps).astype(x.dtype)

    def gelu(self, x):
        return nn.gelu(x)

    def split(self, x, parts):
        return mx.split(x, parts, axis=-1)

    def concatenate(self, parts, axis):
        return mx.concatenate(parts, axis=axis)

    def waves(self, angles):
        """Sines, then cosines."""
        return mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)

    def attention(self, q, k, v):
        """Attention between tokens with the shape (batch, tokens, heads, channels)."""
        q, k, v = (x.transpose(0, 2, 1, 3) for x in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
        return out.transpose(0, 2, 1, 3).flatten(2)
