"""Prepares the conditioning of a mesh: an image of it and its occupied voxels.

`voxels` and `render` replace o_voxel's converter and the Open3D renderer of LATO.2, and
`quantize` follows its dataset code. Adapted from LoHhhha/LATO.2 (MIT).
"""

import numpy as np
from PIL import Image

AZIMUTH, ELEVATION = 45.0, 30.0


def read_obj(path):
    """Read the plain triangle OBJ that the engine writes."""
    vertices, faces = [], []
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            record, *values = line.split() or ["#"]
            if record == "v":
                vertices.append([float(value) for value in values])
            elif record == "f":
                faces.append([int(value) - 1 for value in values])
            elif not record.startswith("#"):
                raise ValueError(f"The input mesh has an unexpected OBJ record: {record}.")
    if not vertices or not faces:
        raise ValueError("The input mesh is empty.")
    if {len(row) for row in vertices} != {3} or {len(row) for row in faces} != {3}:
        raise ValueError("The input mesh must consist of plain triangles.")
    vertices, faces = np.array(vertices, dtype=np.float64), np.array(faces, dtype=np.int64)
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("The input mesh has an invalid position or index.")
    return vertices, faces


def normalize(vertices):
    """Center the mesh in a unit cube."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    return (vertices - (low + high) / 2.0) / max(float((high - low).max()), 1e-7)


def quantize(normalized, faces, resolution):
    """Merge the vertices inside each grid cell. Returns the cells and the remaining faces."""
    positions = normalized + 0.5
    cells = np.clip(np.floor(positions * resolution), 0, resolution - 1).astype(np.int64)
    keys = (cells[:, 0] * resolution + cells[:, 1]) * resolution + cells[:, 2]
    _, cluster, counts = np.unique(keys, return_inverse=True, return_counts=True)
    means = np.stack([np.bincount(cluster, axis) for axis in positions.T], axis=1) / counts[:, None]
    cells = np.clip(np.floor(means * resolution), 0, resolution - 1).astype(np.int32)
    faces = cluster[faces]
    distinct = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0]))
    return cells, faces[distinct]


def occupied_cells(cells, faces, resolution, grid_size):
    """The cells of a coarser grid that the quantized surface touches, in row order. (N, 3)"""
    # Faces without an area do not cross the grid lines in a defined way.
    corners = cells[faces].astype(np.int64)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    faces = faces[normals.any(axis=1)]
    if not len(faces):
        raise ValueError("The input mesh has no surface left on LATO.2's grid.")
    vertices = cells.astype(np.float64) / (resolution - 1.0) - 0.5
    vertices = np.clip(vertices, -0.5 + 1e-6, 0.5 - 1e-6).astype(np.float32)
    # Keep the surface inside the bounds of the grid.
    return voxels(vertices * 0.99999, faces, grid_size, ((-0.5,) * 3, (0.5,) * 3))


def _grid_crossings(start, end, size):
    """Flatten variable-length spans into (span id, grid line) for start < line <= end."""
    first = np.floor(start).astype(np.int32).clip(0, size - 1)
    last = np.floor(end).astype(np.int32).clip(0, size - 1)
    lengths = last - first
    spans = np.repeat(np.arange(len(lengths)), lengths)
    # Number each span backwards from its inclusive last grid line.
    lines = np.arange(1, len(spans) + 1) + (last - lengths.cumsum())[spans]
    return spans, lines


def _mark_grid_edges(triangles, occupied):
    """Intersect the surface with grid edges parallel to the local Z axis."""
    size = len(occupied)
    order = np.argsort(triangles[:, :, 1], axis=1, kind="stable")
    sorted_points = triangles[np.arange(len(order))[:, None], order]
    rows, y = _grid_crossings(sorted_points[:, 0, 1], sorted_points[:, 2, 1], size)
    low, middle, high = sorted_points[rows].transpose(1, 0, 2)
    # Both sides of a scanline start at the same tip of the triangle.
    lower = (y <= middle[:, 1])[:, None]
    tip = np.where(lower, low, high)

    def intersect(side):
        weight = ((y - tip[:, 1]) / (side[:, 1] - tip[:, 1]))[:, None]
        return (1 - weight) * tip[:, ::2] + weight * side[:, ::2]

    a = intersect(middle)
    b = intersect(np.where(lower, high, low))
    ordered = (a[:, 0] <= b[:, 0])[:, None]
    left, right = np.where(ordered, a, b), np.where(ordered, b, a)
    hits, x = _grid_crossings(left[:, 0], right[:, 0], size)
    weight = (x - left[hits, 0]) / (right[hits, 0] - left[hits, 0])
    z = np.floor((1 - weight) * left[hits, 1] + weight * right[hits, 1]).astype(np.int32)
    valid = (z >= 0) & (z < size)
    x, y, z = x[valid], y[hits[valid]], z[valid]
    for dx in (0, 1):
        for dy in (0, 1):
            occupied[x - dx, y - dy, z] = True


def voxels(vertices, faces, grid_size, aabb):
    """The cells of which the surface crosses an edge, in row order. (N, 3)"""
    if not 1 <= grid_size <= 128:
        raise ValueError("Unexpected LATO.2 voxel grid size")
    # Match o_voxel's FP32 translation before double-precision interpolation.
    # LATO.2 needs only the occupied cells, not dual vertices.
    lower, upper = np.asarray(aabb, dtype=np.float32)
    cell_size = (upper - lower) / grid_size
    positions = (np.asarray(vertices, dtype=np.float32) - lower).astype(np.float64) / cell_size
    faces = np.asarray(faces)
    occupied = np.zeros((grid_size,) * 3, dtype=bool)
    # Bound both total traversal and the size of each expanded scanline batch.
    cells = np.floor(positions).astype(np.int32).clip(0, grid_size - 1)
    work = np.prod(np.ptp(cells[faces], axis=1) + 1, axis=1).cumsum()
    if len(work) and work[-1] > 15_000_000:
        raise ValueError("Mesh conditioning exceeds the CPU voxel traversal budget")
    start = 0
    while start < len(work):
        end = np.searchsorted(work, work[start] + 65536, side="right")
        triangles = positions[faces[start:end]]
        for axes in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            _mark_grid_edges(triangles[:, :, axes], occupied.transpose(axes))
        start = end
    return np.argwhere(occupied).astype(np.int32)


def _rasterize(screen, inverse_z, faces, colors, size):
    """Rasterize the conditioning view in bounded batches of pixel centers."""
    depth = np.zeros(size * size)
    pixels = np.zeros((size * size, 3), dtype=np.uint8)
    corners = screen[faces]
    first, second, third = corners.transpose(1, 0, 2)
    across, along = second - first, third - first
    area = across[:, 0] * along[:, 1] - across[:, 1] * along[:, 0]
    # Pixel (x, y) samples (x + 0.5, y + 0.5), including points on the boundary.
    lower = np.ceil(corners.min(axis=1) - 0.5).astype(int).clip(0, size)
    upper = np.floor(corners.max(axis=1) - 0.5).astype(int).clip(-1, size - 1)
    width, height = (upper - lower + 1).T
    counts = np.where(np.abs(area) < 1e-9, 0, width * height)
    # Prefix sums map a flat pixel range back to its triangle and local
    # coordinates. A single large triangle can span several batches.
    starts = np.concatenate(([0], counts.cumsum()))
    batch = 65536
    for start in range(0, starts[-1], batch):
        samples = np.arange(start, min(start + batch, starts[-1]))
        ids = np.searchsorted(starts[1:], samples, side="right")
        offsets = samples - starts[ids]
        x = lower[ids, 0] + offsets % width[ids]
        y = lower[ids, 1] + offsets // width[ids]
        dx, dy = x + 0.5 - first[ids, 0], y + 0.5 - first[ids, 1]
        b = (dx * along[ids, 1] - dy * along[ids, 0]) / area[ids]
        c = (across[ids, 0] * dy - across[ids, 1] * dx) / area[ids]
        a = 1 - b - c
        inside = (a >= 0) & (b >= 0) & (c >= 0)
        idx = y[inside] * size + x[inside]
        ids = ids[inside]
        z0, z1, z2 = inverse_z[faces[ids]].T
        z = a[inside] * z0 + b[inside] * z1 + c[inside] * z2
        # Sort nearest first within each pixel. Exact ties keep the first face.
        order = np.lexsort((-z, idx))
        nearest = order[np.diff(idx[order], prepend=-1) != 0]
        keep = nearest[z[nearest] > depth[idx[nearest]]]
        depth[idx[keep]] = z[keep]
        pixels[idx[keep]] = colors[ids[keep]]
    return pixels.reshape(size, size, 3), depth.reshape(size, size)


def render(vertices, faces, size, padding=1.2):
    """A shaded view of the surface, cropped around it, as (size, size, 3) uint8 pixels."""
    angles = np.deg2rad([AZIMUTH, ELEVATION])
    azimuth, elevation = angles
    direction = np.array([np.cos(azimuth) * np.cos(elevation), np.sin(elevation), np.sin(azimuth) * np.cos(elevation)])
    right = np.cross([0, 1, 0], direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    center = (vertices.max(axis=0) + vertices.min(axis=0)) * 0.5
    centered = vertices - center
    depth = 1.8 - centered @ direction
    inverse_z = 1 / depth
    focal = size / (2 * np.tan(np.deg2rad(25)))
    screen = np.column_stack((size / 2 + centered @ right * focal * inverse_z,
                              size / 2 - centered @ up * focal * inverse_z))
    light = np.array([-0.35, 1, -0.35])
    light /= np.linalg.norm(light)
    faces = np.asarray(faces)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals = normals[valid] / lengths[valid, None]
    normals[normals @ direction < 0] *= -1
    shade = 0.50 + 0.33 * np.maximum(normals @ light, 0) + 0.14 * np.maximum(normals @ direction, 0)
    colors = np.rint(np.array([200, 200, 210]) * shade[:, None]).astype(np.uint8)
    pixels, reverse_depth = _rasterize(screen, inverse_z, faces[valid], colors, size)
    ys, xs = np.where(reverse_depth != 0)
    if not len(xs):
        raise ValueError("The input mesh is not visible in LATO.2's conditioning view")
    side = max(1, int(max(np.ptp(xs), np.ptp(ys)) * padding))
    left = int((xs.min() + xs.max() - side) // 2)
    top = int((ys.min() + ys.max() - side) // 2)
    image = Image.fromarray(pixels).crop((left, top, left + side, top + side))
    return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS))
