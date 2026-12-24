"""Finds the surface of a field and turns it into triangles.

The way from a coarse grid to a fine one, which computes only the cells near the
surface, follows `hierarchical_extract_geometry` of TripoSG, Copyright (c) 2025
VAST-AI-Research and contributors (MIT). MeshHarbor changed it: see the README.
"""

import numpy as np
from scipy.ndimage import maximum_filter

# Shapes are between -1 and 1. The grid is a little larger.
BOUND = 1.005
# The side of the first grid, all of whose points are computed.
COARSE = 64
# Cells where the sign changes are computed in the next grid. A part can be so thin that no
# point of the grid is inside, so cells with a value below NEAR / side are, too. The field
# is similar to a distance: a cell next to a surface has a value of about 700 / side.
NEAR = 768
# How many cells around them are computed, too.
MARGIN = 1


def _positions(cells, side):
    return (cells * (2 * BOUND / side) - BOUND).astype(np.float32)


def _near_surface(grid, side):
    near = np.abs(grid) < NEAR / side
    inside = grid > 0
    for axis in range(3):
        front, back = [slice(None)] * 3, [slice(None)] * 3
        front[axis], back[axis] = slice(1, None), slice(None, -1)
        front, back = tuple(front), tuple(back)
        crossed = inside[front] != inside[back]
        near[front] |= crossed
        near[back] |= crossed
    return near


def extract(field, resolution):
    """Vertices and faces where `field` is zero, on a grid of `resolution` cells per side.

    `field` gives a number for each point (N, 3), positive inside the shape.
    """
    from skimage.measure import marching_cubes

    side = min(COARSE, resolution)
    cells = np.stack(np.indices((side,) * 3), axis=-1).reshape(-1, 3)
    grid = field(_positions(cells, side)).reshape((side,) * 3)
    # The grid holds only the box around the surface. This is where the box begins.
    start = np.zeros(3, dtype=np.int64)
    children = np.stack(np.indices((2, 2, 2)), axis=-1).reshape(-1, 3)
    while side < resolution:
        near = maximum_filter(_near_surface(grid, side).view(np.uint8), size=2 * MARGIN + 1)
        cells = np.argwhere(near)
        if not len(cells):
            break
        low, high = cells.min(axis=0), cells.max(axis=0) + 1
        box = tuple(slice(*limits) for limits in zip(low, high))
        grid = grid[box].repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
        start, side = 2 * (start + low), 2 * side
        cells = (2 * (cells - low)[:, None] + children).reshape(-1, 3)
        grid[tuple(cells.T)] = field(_positions(cells + start, side))
    if not np.isfinite(grid).all() or not grid.min() < 0 < grid.max():
        raise ValueError("TripoSG found no surface. Try another seed or image.")
    vertices, faces, _, _ = marching_cubes(grid, 0.0, gradient_direction="ascent")
    return _positions(vertices + start, side), faces.astype(np.int32)


def simplify(vertices, faces, target):
    if len(faces) <= target:
        return vertices, faces
    from fast_simplification import simplify

    return simplify(np.ascontiguousarray(vertices), np.ascontiguousarray(faces), target_count=target)
