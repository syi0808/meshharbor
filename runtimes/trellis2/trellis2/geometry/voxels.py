"""Sparse voxel grids: row lookup, trilinear sampling and mesh extraction."""

import itertools

import torch


class VoxelIndex:
    """Finds the rows of voxels in a sparse cubic grid by their coordinates.

    Sorted keys and binary search work on every device and need no table of the
    whole grid.
    """

    def __init__(self, coords, size):
        self.size = size
        self.keys, self.rows = torch.sort(self._key(coords))

    def _key(self, coords):
        coords = coords.long()
        return (coords[..., 0] * self.size + coords[..., 1]) * self.size + coords[..., 2]

    def find(self, coords):
        """Row of each voxel, or -1 where the grid has none."""
        keys = self._key(coords)
        slots = torch.searchsorted(self.keys, keys).clamp_(max=len(self.keys) - 1)
        inside = ((coords >= 0) & (coords < self.size)).all(dim=-1)
        found = inside & (self.keys[slots] == keys)
        return torch.where(found, self.rows[slots], -1)


def neighbor_rows(coords, size):
    """Rows of the 27 voxels around each voxel, with `len(coords)` for missing ones.

    The order of the last axis is that of a flattened 3x3x3 kernel.
    """
    index = VoxelIndex(coords, size)
    missing = len(coords)
    rows = torch.empty((missing, 27), dtype=torch.int32, device=coords.device)
    for i, offset in enumerate(itertools.product((-1, 0, 1), repeat=3)):
        found = index.find(coords + torch.tensor(offset, dtype=coords.dtype, device=coords.device))
        rows[:, i] = torch.where(found < 0, missing, found)
    return rows


def sample_voxels(values, coords, size, points, chunk=1 << 18):
    """Interpolate voxel values at points in grid units.

    A value sits at the center of its voxel, `coords + 0.5`. Missing voxels are
    left out of the weights, so values do not fade at the border of the surface.
    Points without any voxel around them get zero.
    """
    index = VoxelIndex(coords, size)
    values = values.float()
    result = torch.zeros((len(points), values.shape[1]), device=points.device)
    for start in range(0, len(points), chunk):
        part = points[start : start + chunk]
        lower = torch.floor(part - 0.5)
        fraction = part - 0.5 - lower
        total = torch.zeros((len(part), values.shape[1]), device=points.device)
        weights = torch.zeros((len(part), 1), device=points.device)
        for corner in itertools.product((0, 1), repeat=3):
            corner = torch.tensor(corner, device=points.device)
            rows = index.find(lower.long() + corner)
            weight = torch.where(corner == 1, fraction, 1 - fraction).prod(dim=1)
            weight = torch.where(rows < 0, 0.0, weight).unsqueeze(1)
            total += values[rows.clamp(min=0)] * weight
            weights += weight
        result[start : start + chunk] = total / weights.clamp(min=1e-12)
    return result


# The four voxels around the grid edge that leaves a voxel along x, y and z.
EDGE_VOXELS = (
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
)


def edge_quads(coords, size, crossed):
    """Connect the dual vertices around every crossed grid edge.

    `crossed` has one flag per voxel and axis. Returns the rows of the four
    voxels of each quad and the (voxel, axis) pair it came from. Edges with a
    missing voxel have no quad.
    """
    voxel, axis = torch.nonzero(crossed, as_tuple=True)
    offsets = torch.tensor(EDGE_VOXELS, dtype=coords.dtype, device=coords.device)
    quads = VoxelIndex(coords, size).find(coords[voxel].unsqueeze(1) + offsets[axis])
    complete = (quads >= 0).all(dim=1)
    return quads[complete], voxel[complete], axis[complete]


def dual_grid_mesh(coords, vertices, crossed, split_weights, size):
    """Extract the mesh of a flexible dual grid in the cube [-0.5, 0.5].

    `vertices` are positions inside each voxel, `crossed` flags the grid edges
    that the surface crosses, and `split_weights` decide which diagonal splits
    each quad.
    """
    positions = (coords.float() + vertices.float()) / size - 0.5
    quads, _, _ = edge_quads(coords, size, crossed)
    weights = split_weights.float().reshape(-1)[quads]
    first = weights[:, 0] * weights[:, 2] > weights[:, 1] * weights[:, 3]
    faces = torch.where(
        first.unsqueeze(1), quads[:, [0, 1, 2, 0, 2, 3]], quads[:, [0, 1, 3, 3, 1, 2]]
    )
    return positions, faces.reshape(-1, 3).int()
