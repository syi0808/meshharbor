"""The tests run on the CPU, without weights or a network."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)


@pytest.fixture
def sphere_voxels():
    """Shape decoder output for a sphere of 16^3 voxels."""
    size = 16
    grid = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), axis=-1)
    inside = np.linalg.norm(grid - size / 2, axis=-1) < 6
    # Here inside describes a voxel's upper corner, where its three edges end. Every
    # voxel around a crossed edge has a dual vertex.
    crossings = np.stack([inside != np.roll(inside, 1, axis=axis) for axis in range(3)], axis=-1)
    active = np.zeros_like(inside)
    for axis in range(3):
        for shift in ((0, 0), (0, 1), (1, 0), (1, 1)):
            active |= np.roll(crossings[..., axis], np.insert(shift, axis, 0), axis=(0, 1, 2))
    voxels = np.argwhere(active)
    attributes = np.zeros((len(voxels), 7), dtype=np.float32)
    attributes[:, 3:6] = np.where(crossings[active], 1, -1)
    return attributes, np.column_stack([np.zeros(len(voxels), dtype=np.int32), voxels])
