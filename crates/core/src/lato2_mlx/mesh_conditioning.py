import sys
import types

import numpy as np
from PIL import Image
import torch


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


def mesh_voxels(vertices, faces, grid_size, aabb):
    if not isinstance(grid_size, int) or not 1 <= grid_size <= 128:
        raise ValueError("Unexpected LATO.2 voxel grid size")
    # Match the pinned converter's FP32 translation before double-precision
    # interpolation. LATO.2 needs only the occupied cells, not dual vertices.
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
    return torch.from_numpy(np.argwhere(occupied).astype(np.int32)), None, None


class WhiteModelRenderer:
    def __init__(self, img_res, crop_padding, **options):
        self.resolution = img_res
        self.padding = crop_padding

    def render(self, vertices, faces, num_views, azimuths, elevations):
        if num_views != 1:
            raise ValueError("LATO.2 Mesh to Mesh uses exactly one conditioning view")
        angles = np.deg2rad([azimuths[0], elevations[0]])
        azimuth, elevation = angles
        direction = np.array([np.cos(azimuth) * np.cos(elevation), np.sin(elevation), np.sin(azimuth) * np.cos(elevation)])
        right = np.cross([0, 1, 0], direction)
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        center = (vertices.max(axis=0) + vertices.min(axis=0)) * 0.5
        centered = vertices - center
        height = width = self.resolution
        depth = 1.8 - centered @ direction
        inverse_z = 1 / depth
        focal = width / (2 * np.tan(np.deg2rad(25)))
        screen = np.column_stack((width / 2 + centered @ right * focal * inverse_z,
                                  height / 2 - centered @ up * focal * inverse_z))
        reverse_depth = np.full((height, width), 0.0)
        pixels = np.zeros((height, width, 3), dtype=np.uint8)
        light = np.array([-0.35, 1, -0.35])
        light /= np.linalg.norm(light)
        for face in faces:
            corners = screen[face]
            minimum = np.floor(corners.min(axis=0)).astype(int).clip(0, width - 1)
            maximum = np.ceil(corners.max(axis=0)).astype(int).clip(0, width - 1)
            px, py = np.meshgrid(np.arange(minimum[0], maximum[0] + 1), np.arange(minimum[1], maximum[1] + 1))
            first, second, third = corners
            across, along = second - first, third - first
            signed_area = across[0] * along[1] - across[1] * along[0]
            if abs(signed_area) < 1e-9:
                continue
            column, row = px + 0.5 - first[0], py + 0.5 - first[1]
            weight_b = (column * along[1] - row * along[0]) / signed_area
            weight_c = (across[0] * row - across[1] * column) / signed_area
            weight_a = 1 - weight_b - weight_c
            closest = weight_a * inverse_z[face[0]] + weight_b * inverse_z[face[1]] + weight_c * inverse_z[face[2]]
            keep = (weight_a >= 0) & (weight_b >= 0) & (weight_c >= 0) & (closest > reverse_depth[py, px])
            if not np.any(keep):
                continue
            triangle = vertices[face]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            norm = np.linalg.norm(normal)
            if norm <= 1e-12:
                continue
            normal /= norm
            if normal @ direction < 0:
                normal *= -1
            shade = 0.50 + 0.33 * max(normal @ light, 0) + 0.14 * max(normal @ direction, 0)
            pixels[py[keep], px[keep]] = np.rint(np.array([200, 200, 210]) * shade)
            reverse_depth[py[keep], px[keep]] = closest[keep]
        ys, xs = np.where(reverse_depth != 0)
        if not len(xs):
            raise ValueError("LATO.2 conditioning produced an empty view")
        size = max(1, int(max(np.ptp(xs), np.ptp(ys)) * self.padding))
        left = int((xs.min() + xs.max() - size) // 2)
        top = int((ys.min() + ys.max() - size) // 2)
        image = Image.fromarray(pixels).crop((left, top, left + size, top + size))
        return [np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))], []


def install():
    voxels = types.ModuleType("o_voxel")
    convert = types.ModuleType("o_voxel.convert")
    voxels.convert = convert
    convert.mesh_to_flexible_dual_grid = mesh_voxels
    renderer = types.ModuleType("dataset.mesh_render")
    renderer.WhiteModelRenderer = WhiteModelRenderer
    sys.modules.update({"o_voxel": voxels, "o_voxel.convert": convert, "dataset.mesh_render": renderer})
