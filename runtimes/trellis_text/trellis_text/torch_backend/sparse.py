"""Features on the occupied cells of one object's grid, and the layers that change cells."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sparse_conv import SparseConv3d


class SparseTensor:
    """`feats` (N, C) on `coords` (N, 3). `cache` holds what depends on the cells only."""

    def __init__(self, feats, coords, cache=None, finer=None):
        if len(feats) != len(coords) or coords.shape[1] != 3:
            raise ValueError("Sparse features need one (x, y, z) cell per row.")
        self.feats = feats
        self.coords = coords
        self.cache = {} if cache is None else cache
        self.finer = finer

    def replace(self, feats):
        return SparseTensor(feats, self.coords, self.cache, self.finer)


def downsample(x, factor=2):
    """Average the cells of each block. The result remembers how to undo it."""
    if "coarser" not in x.cache:
        # Shared by all sampling steps, together with what the coarse cells cache.
        x.cache["coarser"] = (*torch.unique(x.coords // factor, dim=0, return_inverse=True), {})
    coords, parent, cache = x.cache["coarser"]
    # TRELLIS trained with scatter_reduce's default include_self=True, which counts the
    # zero that it starts from as one more cell.
    feats = torch.zeros((len(coords), x.feats.shape[1]), dtype=x.feats.dtype, device=x.feats.device)
    feats = feats.scatter_reduce(0, parent[:, None].expand_as(x.feats), x.feats, reduce="mean")
    return SparseTensor(feats, coords, cache, finer=(x, parent))


def upsample(x):
    """Copy each cell's features back to the cells that `downsample` averaged."""
    finer, parent = x.finer
    return finer.replace(x.feats[parent])


def subdivide(x):
    """Replace every cell with its eight children."""
    steps = torch.tensor([0, 1], device=x.coords.device, dtype=x.coords.dtype)
    children = torch.cartesian_prod(steps, steps, steps)
    coords = (x.coords[:, None] * 2 + children).reshape(-1, 3)
    return SparseTensor(x.feats.repeat_interleave(8, dim=0), coords)


class SparseGroupNorm32(nn.GroupNorm):
    """Normalizes over all cells of the object, in float32."""

    def forward(self, feats):
        normalized = F.group_norm(
            feats.T[None].float(), self.num_groups, self.weight, self.bias, self.eps)
        return normalized[0].T.to(feats.dtype)


__all__ = ["SparseConv3d", "SparseGroupNorm32", "SparseTensor", "downsample", "subdivide", "upsample"]
