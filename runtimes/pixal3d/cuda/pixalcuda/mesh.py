"""Extract a triangle mesh from the shape decoder's output.

The flexible dual grid algorithm of TRELLIS.2 (o_voxel.convert), in numpy. The
decoder writes seven channels per voxel:
  0-2  offset of the dual vertex, before a sigmoid
  3-5  whether the surface crosses the voxel's edge along x, y and z (> 0)
  6    weight that selects the diagonal of a quad, before a softplus
"""

import numpy as np

# The four voxels around an edge along x, y and z. Their dual vertices form a quad.
_EDGE_NEIGHBORS = np.array([
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
], dtype=np.int64)
_SPLIT_02 = np.array([0, 1, 2, 0, 2, 3])
_SPLIT_13 = np.array([0, 1, 3, 3, 1, 2])
_VOXEL_MARGIN = 0.5


def _pack(coordinates):
    return (coordinates[:, 0] << 42) | (coordinates[:, 1] << 21) | coordinates[:, 2]


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -88, 88)))


def _softplus(values):
    return np.where(values > 20, values, np.log1p(np.exp(np.minimum(values, 20))))


def decoder_output_to_mesh(attributes, coordinates, resolution):
    """Return float32 vertices in [-0.5, 0.5] and int64 triangles.

    attributes: [N, 7] decoder output
    coordinates: [N, 4] unique voxels as (batch, x, y, z)
    """
    offsets = (1 + 2 * _VOXEL_MARGIN) * _sigmoid(attributes[:, 0:3]) - _VOXEL_MARGIN
    crossed = attributes[:, 3:6] > 0
    weights = _softplus(attributes[:, 6]).astype(np.float32)
    voxels = coordinates[:, 1:4].astype(np.int64)

    # A quad exists only where all four voxels around the crossed edge do.
    corners = (voxels[:, None, None] + _EDGE_NEIGHBORS)[crossed].reshape(-1, 3)
    keys = _pack(voxels)
    order = np.argsort(keys)
    wanted = _pack(corners)
    slots = np.searchsorted(keys, wanted, sorter=order).clip(0, len(keys) - 1)
    indices = order[slots]
    quads = indices.reshape(-1, 4)[(keys[indices] == wanted).reshape(-1, 4).all(axis=1)]
    if not len(quads):
        raise ValueError("The decoded shape has no surface")

    voxel_size = np.float32(1) / np.float32(resolution)
    vertices = (voxels.astype(np.float32) + offsets.astype(np.float32)) * voxel_size + np.float32(-0.5)
    corner_weights = weights[quads]
    first = corner_weights[:, 0] * corner_weights[:, 2] > corner_weights[:, 1] * corner_weights[:, 3]
    triangles = np.where(first[:, None], quads[:, _SPLIT_02], quads[:, _SPLIT_13]).reshape(-1, 3)
    return vertices, triangles
