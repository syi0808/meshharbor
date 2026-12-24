"""Metal versions of the heavy layers. They take and return PyTorch tensors.

Metal works in FP16 and everything between the layers stays in PyTorch, unless a whole
flow model moves to Metal, see vertex_flow.py and topology_flow.py.
"""
import mlx.core as mx
import torch
from torch import nn

from ..sparse_conv import SparseConv3d
from . import kernels, probes

# The most neighbor values that one sparse convolution step gathers.
SPARSE_STEP_VALUES = 8_000_000


def weights(module, permutation=None):
    weight = module.weight if permutation is None else module.weight.permute(*permutation)
    kernel = kernels.array(weight.contiguous())
    bias = None if module.bias is None else kernels.array(module.bias)
    mx.eval(kernel if bias is None else (kernel, bias))
    return kernel, bias


class MetalLinear(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.kernel, self.bias = weights(source)

    def parts(self, value):
        # Keep the FP16 matrix product separate from its bias. The flow stacks
        # can add the bias in the same pass as the FP32 residual update.
        return value @ self.kernel.T, self.bias

    def project(self, value):
        return kernels.with_bias(self.parts(value))

    def forward(self, x):
        return kernels.tensor(self.project(kernels.array(x)), x.dtype)


def _bias_gelu(hidden, bias, table):
    if bias is not None and hidden.size and hidden.shape[-1] % 4 == 0:
        kernel = probes.bias_gelu_kernel()
        if kernel is not None:
            return kernels.metal_bias_gelu(kernel, hidden, bias, table)
    values = hidden if bias is None else hidden + bias
    return mx.take(table, values.view(mx.uint16))


class MetalMlp(nn.Module):
    """Linear, GELU, Linear. The wide hidden layer stays on Metal."""

    def __init__(self, first, activation, last):
        super().__init__()
        self.first, self.activation, self.last = first, activation, last

    def parts(self, value):
        hidden, bias = self.first.parts(value)
        return self.last.parts(_bias_gelu(hidden, bias, kernels.gelu_table(self.activation.approximate)))

    def forward(self, x):
        return kernels.tensor(kernels.with_bias(self.parts(kernels.array(x))), x.dtype)


class MetalConnectionPredictor(nn.Module):
    """Score both endpoint orders without building two FP32 pair buffers on the CPU."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, u, v):
        u, v = kernels.array(u), kernels.array(v)
        uv, vu = (kernels.tensor(kernels.with_bias(self.mlp.parts(mx.concatenate(pair, axis=-1))), torch.float32)
                  for pair in ((u, v), (v, u)))
        # Keep the original FP32 symmetrization before the decoder thresholds edges.
        return ((uv + vu) / 2.0).squeeze(-1)


class MetalConv3d(nn.Module):
    def __init__(self, source):
        super().__init__()
        if source.padding_mode != "zeros" or source.groups != 1:
            raise ValueError("Metal runs only zero-padded Conv3d layers without groups.")
        self.kernel, self.bias = weights(source, (0, 2, 3, 4, 1))
        self.options = source.stride, source.padding, source.dilation

    def forward(self, x):
        result = mx.conv3d(kernels.array(x.permute(0, 2, 3, 4, 1).contiguous()), self.kernel, *self.options)
        result = kernels.with_bias((result, self.bias))
        return kernels.tensor(result.transpose(0, 4, 1, 2, 3), x.dtype)


class MetalAttention(nn.Module):
    """Attention over (batch, heads, tokens, width)."""

    def forward(self, q, k, v):
        result = mx.fast.scaled_dot_product_attention(
            kernels.array(q), kernels.array(k), kernels.array(v), scale=q.shape[-1] ** -0.5)
        return kernels.tensor(result, q.dtype)


class MetalSparseConv3d(SparseConv3d):
    """A submanifold convolution as a matrix product over each cell's gathered neighbors."""

    def __init__(self, source):
        nn.Module.__init__(self)
        self.kernel_size = source.kernel_size
        self.kernel, self.bias = weights(source.conv)

    def _gathered(self, x):
        key = ("metal neighbors", self.kernel_size)
        if key not in x.cache:
            table = self.neighbors(x)
            # Missing neighbors read the row of zeros after the last cell.
            x.cache[key] = torch.where(table < 0, len(table), table).numpy()
        return x.cache[key]

    def forward(self, x):
        channels, inputs = self.kernel.shape[0], self.kernel.shape[-1]
        packed = kernels.array(x.feats)
        if self.kernel_size == 1:
            # See sparse_conv3d for this kernel's layout.
            result = kernels.with_bias((packed @ self.kernel.reshape(inputs, channels), self.bias))
            return x.replace(kernels.tensor(result, x.feats.dtype))
        kernel = self.kernel.reshape(channels, -1).T
        packed = mx.concatenate((packed, mx.zeros((1, inputs), dtype=packed.dtype)))
        table = self._gathered(x)
        step = max(1, SPARSE_STEP_VALUES // len(kernel))
        output = []
        for start in range(0, len(table), step):
            rows = mx.array(table[start:start + step])
            values = mx.take(packed, rows, axis=0).reshape(len(rows), -1)
            output.append(kernels.tensor(kernels.with_bias((values @ kernel, self.bias)), x.feats.dtype))
        return x.replace(torch.cat(output, dim=0))


class ContextCache:
    """The keys and values of one conditioning, shared by the blocks of one flow."""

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
