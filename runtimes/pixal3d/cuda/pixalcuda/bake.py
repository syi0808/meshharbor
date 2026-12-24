"""Sample the decoded material at surface points, and fill the rest of the atlas."""

import numpy as np


class VoxelSampler:
    """Trilinear sparse lookup with one sorted index and one lazy KD-tree."""

    def __init__(self, coordinates, attributes, grid_size=512):
        self.coordinates = np.asarray(coordinates, dtype=np.int64)
        self.attributes = np.asarray(attributes, dtype=np.float32)
        self.grid_size = grid_size
        if self.coordinates.shape != (len(self.attributes), 3) or not len(self.attributes):
            raise ValueError("Voxel coordinates/attributes must be aligned and nonempty")
        if self.coordinates.min() < 0 or self.coordinates.max() >= 1 << 20:
            raise ValueError("Voxel fields must fit unsigned 20-bit values")
        keys = self.pack(self.coordinates)
        self.order = np.argsort(keys)
        self.keys = keys[self.order]
        self.tree = None

    @staticmethod
    def pack(coordinates):
        return (coordinates[..., 0] << 40) | (coordinates[..., 1] << 20) | coordinates[..., 2]

    def sample(self, positions):
        positions = np.asarray(positions, dtype=np.float32)
        voxel_positions = (positions + 0.5) * self.grid_size - 0.5
        lower = np.floor(voxel_positions).astype(np.int64)
        fraction = voxel_positions - lower
        output = np.zeros((len(positions), self.attributes.shape[1]), dtype=np.float32)
        total = np.zeros(len(positions), dtype=np.float32)
        for offset in np.ndindex(2, 2, 2):
            corners = lower + offset
            valid = ((corners >= 0) & (corners < 1 << 20)).all(-1)
            packed = self.pack(corners.clip(0, (1 << 20) - 1))
            indices = np.searchsorted(self.keys, packed).clip(0, len(self.keys) - 1)
            valid &= self.keys[indices] == packed
            weights = np.prod(np.where(np.asarray(offset), fraction, 1 - fraction), axis=1)
            output[valid] += self.attributes[self.order[indices[valid]]] * weights[valid, None]
            total[valid] += weights[valid]
        present = total > 0
        output[present] /= total[present, None]
        if not present.all():
            from scipy.spatial import cKDTree
            if self.tree is None:
                self.tree = cKDTree((self.coordinates + 0.5) / self.grid_size - 0.5)
            _, nearest = self.tree.query(positions[~present], k=1)
            output[~present] = self.attributes[nearest]
        return output


def fill_uncovered(mask, *images):
    """Give every texel outside the mask the value of the nearest covered one."""
    from scipy.ndimage import distance_transform_edt

    rows, columns = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return [image[rows, columns] for image in images]
