"""Submanifold sparse 3D convolution in plain PyTorch.

It replaces spconv's SubMConv3d for inference: stride 1, output on the input's cells,
and spconv's checkpoint layout. Memory use is bounded by CHUNK_VALUES.
"""

import itertools

import torch
import torch.nn as nn

# The most feature values that one step gathers or produces.
CHUNK_VALUES = 64_000_000


def neighbor_table(cells, kernel_size, dilation=1):
    """The row of the active cell below each kernel weight, or -1. (N, kernel_size ** 3)

    `cells` holds distinct integer (x, y, z) rows. The kernel's last axis runs over z.
    """
    if kernel_size % 2 == 0:
        raise ValueError("A submanifold convolution needs an odd kernel size.")
    count = len(cells)
    table = torch.empty((count, kernel_size ** 3), dtype=torch.int32, device=cells.device)
    if not count:
        return table
    reach = kernel_size // 2 * dilation
    cells = cells.long()
    # The margin keeps cells outside the bounds from aliasing cells in the next row.
    low = cells.amin(0) - reach
    size = (cells.amax(0) + reach + 1 - low).tolist()
    if size[0] * size[1] * size[2] >= 2 ** 62:
        raise ValueError("The sparse grid is too large.")
    strides = (size[1] * size[2], size[2], 1)
    keys = ((cells - low) * torch.tensor(strides, device=cells.device)).sum(1)
    ordered, order = keys.sort()
    if bool((ordered[1:] == ordered[:-1]).any()):
        raise ValueError("A sparse convolution needs distinct cells.")
    steps = range(-reach, reach + 1, dilation)
    for column, offset in enumerate(itertools.product(steps, repeat=3)):
        wanted = keys + sum(o * s for o, s in zip(offset, strides))
        place = torch.searchsorted(ordered, wanted).clamp_(max=count - 1)
        table[:, column] = torch.where(ordered[place] == wanted, order[place], -1).int()
    return table


def sparse_conv3d(features, table, weight, bias=None):
    """Convolve (N, in) features with an (out, k, k, k, in) spconv kernel."""
    channels, inputs = weight.shape[0], weight.shape[-1]
    if features.shape[1] != inputs:
        raise ValueError(f"Expected {inputs} channels, got {features.shape[1]}.")
    if weight.shape[1:4] == (1, 1, 1):
        # spconv reads the buffer of a 1x1x1 kernel as (in, out) without transposing it,
        # in training too, so that is what the checkpoints contain.
        out = features @ weight.reshape(inputs, channels)
        return out if bias is None else out + bias
    kernel = weight.reshape(channels, -1, inputs)
    if table.shape != (len(features), kernel.shape[1]):
        raise ValueError("The neighbor table does not match the features and the kernel.")
    # Half-precision products are summed in float32.
    out = torch.zeros((len(features), channels), device=features.device,
                      dtype=torch.promote_types(features.dtype, torch.float32))
    rows_per_step = max(1, CHUNK_VALUES // (inputs + channels))
    for column in range(table.shape[1]):
        cell_weight = kernel[:, column].T
        for rows in torch.nonzero(table[:, column] >= 0).squeeze(1).split(rows_per_step):
            product = features[table[rows, column].long()] @ cell_weight
            out.index_add_(0, rows, product.to(out.dtype))
    if bias is not None:
        out += bias
    return out.to(features.dtype)


class _Kernel(nn.Module):
    """Holds the parameters under the names that spconv gives them."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))


class SparseConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = _Kernel(in_channels, out_channels, kernel_size)

    def neighbors(self, x):
        """Shared by all layers that run on the same cells."""
        if self.kernel_size == 1:
            return None
        key = ("neighbors", self.kernel_size)
        if key not in x.cache:
            x.cache[key] = neighbor_table(x.coords, self.kernel_size)
        return x.cache[key]

    def forward(self, x):
        # LATO.2 convolves in float32, also inside its bfloat16 autocast.
        with torch.autocast(x.feats.device.type, enabled=False):
            out = sparse_conv3d(x.feats.float(), self.neighbors(x), self.conv.weight, self.conv.bias)
        return x.replace(out.type(x.feats.dtype))
