"""Array operations of the models in MLX."""

import gc

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


class MlxOps:
    name = "mlx"
    # Bytes of gathered neighbors that a sparse convolution holds at once.
    conv_budget = 1 << 29
    # The rest of the pipeline works on PyTorch tensors in main memory.
    device = torch.device("cpu")

    def load(self, path):
        return mx.load(str(path))

    def from_torch(self, tensor):
        return mx.array(tensor.numpy())

    def to_torch(self, x):
        # NumPy has no bfloat16.
        return torch.from_numpy(np.array(x.astype(mx.float32)))

    def cast(self, x, dtype):
        return x.astype(DTYPES[dtype])

    def compile(self, function):
        return mx.compile(function)

    def finish(self, x):
        """Compute pending work now, so that its inputs can be freed."""
        mx.eval(x)

    def release(self):
        # Compiled networks refer to themselves, so counting references does not free them.
        gc.collect()
        mx.clear_cache()

    def linear(self, x, weight, bias=None):
        return x @ weight.T if bias is None else mx.addmm(bias, x, weight.T)

    def layer_norm(self, x, eps, weight=None, bias=None):
        return mx.fast.layer_norm(x.astype(mx.float32), weight, bias, eps).astype(x.dtype)

    def rms_norm(self, x, gamma):
        normal = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-12)
        return (normal * gamma).astype(x.dtype)

    def silu(self, x):
        return nn.silu(x)

    def gelu(self, x, approximate):
        return nn.gelu_approx(x) if approximate else nn.gelu(x)

    def split(self, x, parts):
        return mx.split(x, parts, axis=-1)

    def concatenate(self, parts, axis):
        return mx.concatenate(parts, axis=axis)

    def permute(self, x, axes):
        return x.transpose(*axes)

    def repeat(self, x, times):
        """Repeat every channel `times` times in place."""
        return mx.repeat(x, times, axis=-1)

    def rotate(self, x, cos, sin, interleaved):
        """Turn pairs of channels by an angle per token.

        A pair is two neighbors if `interleaved`, or else the same place in the
        two halves of the channels.
        """
        axis = -1 if interleaved else -2
        shape = (-1, 2) if interleaved else (2, -1)
        pairs = x.astype(mx.float32).reshape(*x.shape[:-1], *shape)
        real, imaginary = (mx.take(pairs, i, axis=axis) for i in (0, 1))
        cos, sin = cos[:, None], sin[:, None]
        turned = [real * cos - imaginary * sin, real * sin + imaginary * cos]
        return mx.stack(turned, axis=axis).reshape(x.shape).astype(x.dtype)

    def attention(self, q, k, v):
        """Attention between sets of tokens with the shape (tokens, heads, channels)."""
        scale = q.shape[-1] ** -0.5
        q, k, v = (x.transpose(1, 0, 2)[None] for x in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
        return out[0].transpose(1, 0, 2).reshape(q.shape[2], -1)

    def conv3d(self, x, weight, bias):
        """Dense 3x3x3 convolution of a volume with its channels last."""
        return mx.conv3d(x[None], weight.transpose(0, 2, 3, 4, 1), padding=1)[0] + bias

    def sparse_conv(self, x, neighbors, weight, bias):
        """3x3x3 convolution over the voxels that exist.

        `neighbors` lists the rows of the 27 voxels around each one, with
        `len(x)` for those that are missing. They count as zero.
        """
        width = 27 * x.shape[1]
        weight = weight.reshape(-1, width)
        padded = mx.concatenate([x, mx.zeros((1, x.shape[1]), dtype=x.dtype)])
        rows = max(1, self.conv_budget // (width * x.dtype.size))
        parts = []
        for start in range(0, x.shape[0], rows):
            part = neighbors[start : start + rows]
            gathered = padded[part].reshape(part.shape[0], width)
            parts.append(self.linear(gathered, weight, bias))
            if x.shape[0] > rows:
                mx.eval(parts[-1])
        return mx.concatenate(parts)
