"""UV unwrapping and the texels that each triangle covers. Must not import torch."""

import numpy as np


def uv_unwrap(vertices, faces):
    """Return faces and [0, 1] UV coordinates of a new atlas, and the source vertex of each new vertex."""
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
    options = xatlas.ChartOptions()
    options.max_iterations = 0  # Chart optimization is slow and changes little.
    atlas.generate(chart_options=options)
    mapping, faces, uvs = atlas[0]
    return faces, uvs, mapping


def rasterize_uv(uvs, faces, texture_size):
    """Return the triangle at each texel center (-1 = none) and its barycentric weights."""
    owners = np.full((texture_size, texture_size), -1, dtype=np.int32)
    weights = np.zeros((texture_size, texture_size, 3), dtype=np.float32)
    triangles = (uvs * texture_size)[faces]
    lower = np.clip(np.floor(triangles.min(axis=1)).astype(np.int32), 0, texture_size - 1)
    upper = np.clip(np.ceil(triangles.max(axis=1)).astype(np.int32), 0, texture_size - 1)
    origins = triangles[:, 0]
    first, second = triangles[:, 1] - origins, triangles[:, 2] - origins
    d00 = np.sum(first * first, axis=1)
    d01 = np.sum(first * second, axis=1)
    d11 = np.sum(second * second, axis=1)
    scales = 1.0 / (d00 * d11 - d01 * d01 + 1e-10)
    for face in np.flatnonzero((lower < upper).all(axis=1)):
        columns = np.arange(lower[face, 0], upper[face, 0] + 1)
        rows = np.arange(lower[face, 1], upper[face, 1] + 1)
        x = columns + 0.5 - origins[face, 0]
        y = (rows + 0.5 - origins[face, 1])[:, None]
        along_first = x * first[face, 0] + y * first[face, 1]
        along_second = x * second[face, 0] + y * second[face, 1]
        v = (d11[face] * along_first - d01[face] * along_second) * scales[face]
        w = (d00[face] * along_second - d01[face] * along_first) * scales[face]
        inside_rows, inside_columns = np.nonzero((v >= 0) & (w >= 0) & (v + w <= 1))
        if not len(inside_rows):
            continue
        v, w = v[inside_rows, inside_columns], w[inside_rows, inside_columns]
        target = rows[inside_rows], columns[inside_columns]
        owners[target] = face
        weights[target] = np.stack((1.0 - v - w, v, w), axis=1)
    return owners, weights
