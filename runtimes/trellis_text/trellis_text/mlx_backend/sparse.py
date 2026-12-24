"""Features on the occupied cells of one object's grid, and the layers that change cells.

The cells stay NumPy arrays: MLX has no unique or nonzero, and nothing differentiates them.
"""

import itertools

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .kernels import sparse_conv3d


class SparseTensor:
    """`feats` (N, C) on `coords` (N, 3). `cache` holds what depends on the cells only."""

    def __init__(self, feats, coords, cache=None, finer=None):
        if feats.shape[0] != len(coords) or coords.shape[1] != 3:
            raise ValueError("Sparse features need one (x, y, z) cell per row.")
        self.feats = feats
        self.coords = coords
        self.cache = {} if cache is None else cache
        self.finer = finer

    def replace(self, feats):
        return SparseTensor(feats, self.coords, self.cache, self.finer)


def neighbor_table(coords):
    """The row of the cell below each weight of a 3x3x3 kernel, or -1. (N, 27)"""
    # The one-cell margin keeps cells outside the bounds from wrapping around.
    cells = tuple((coords - coords.min(axis=0) + 1).T)
    grid = np.full([axis.max() + 2 for axis in cells], -1, dtype=np.int32)
    grid[cells] = np.arange(len(coords), dtype=np.int32)
    table = np.empty((len(coords), 27), dtype=np.int32)
    for column, offset in enumerate(itertools.product((-1, 0, 1), repeat=3)):
        table[:, column] = grid[tuple(axis + step for axis, step in zip(cells, offset))]
    return mx.array(table)


def unique_rows(cells):
    rows, inverse = np.unique(cells, axis=0, return_inverse=True)
    return rows, inverse.reshape(-1)


def downsample(x, factor=2):
    """Average the cells of each block. The result remembers how to undo it."""
    if "coarser" not in x.cache:
        # Shared by all sampling steps, together with what the coarse cells cache.
        coords, parent = unique_rows(x.coords // factor)
        # TRELLIS trained with torch.scatter_reduce's default include_self=True, which
        # counts the zero that it starts from as one more cell.
        counts = mx.array(np.bincount(parent)[:, None] + 1)
        x.cache["coarser"] = (coords, mx.array(parent), counts, {})
    coords, parent, counts, cache = x.cache["coarser"]
    total = mx.zeros((len(coords), x.feats.shape[1]), dtype=x.feats.dtype).at[parent].add(x.feats)
    return SparseTensor(total / counts.astype(total.dtype), coords, cache, finer=(x, parent))


def upsample(x):
    """Copy each cell's features back to the cells that `downsample` averaged."""
    finer, parent = x.finer
    return finer.replace(x.feats[parent])


def subdivide(x):
    """Replace every cell with its eight children."""
    children = np.array(list(itertools.product((0, 1), repeat=3)), dtype=x.coords.dtype)
    coords = (x.coords[:, None] * 2 + children).reshape(-1, 3)
    return SparseTensor(mx.repeat(x.feats, 8, axis=0), coords)


class _Kernel(nn.Module):
    """Holds the parameters under the names that spconv gives them."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.weight = mx.zeros((out_channels, *(kernel_size,) * 3, in_channels))
        self.bias = mx.zeros((out_channels,))


class SparseConv3d(nn.Module):
    """Submanifold convolution with spconv's (out, k, k, k, in) checkpoint layout."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if kernel_size not in (1, 3):
            raise ValueError("Only 1x1x1 and 3x3x3 sparse kernels are supported.")
        self.kernel_size = kernel_size
        self.conv = _Kernel(in_channels, out_channels, kernel_size)

    def __call__(self, x):
        weight, bias = self.conv.weight, self.conv.bias
        channels, inputs = weight.shape[0], weight.shape[-1]
        if self.kernel_size == 1:
            # spconv reads the buffer of a 1x1x1 kernel as (in, out) without transposing it,
            # in training too, so that is what the checkpoints contain.
            return x.replace(x.feats @ weight.reshape(inputs, channels) + bias)
        if "neighbors" not in x.cache:
            x.cache["neighbors"] = neighbor_table(x.coords)
        kernel = weight.reshape(channels, 27, inputs).transpose(1, 2, 0)
        return x.replace(sparse_conv3d(x.feats, x.cache["neighbors"], kernel, bias))


class SparseGroupNorm32(nn.Module):
    """Normalizes over all cells of the object, in float32."""

    def __init__(self, groups, channels):
        super().__init__()
        self.groups = groups
        self.weight = mx.ones((channels,))
        self.bias = mx.zeros((channels,))

    def __call__(self, feats):
        groups = feats.astype(mx.float32).reshape(feats.shape[0], self.groups, -1)
        centered = groups - mx.mean(groups, axis=(0, 2), keepdims=True)
        variance = mx.mean(mx.square(centered), axis=(0, 2), keepdims=True)
        normalized = (centered * mx.rsqrt(variance + 1e-5)).reshape(feats.shape)
        return (normalized * self.weight + self.bias).astype(feats.dtype)
