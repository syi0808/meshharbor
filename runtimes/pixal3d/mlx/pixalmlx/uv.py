"""UV unwrapping. This module must not import MLX: it runs in the mesh process."""

import numpy as np


def uv_unwrap(vertices, faces):
    """UV unwrap a mesh using xatlas.

    Args:
        vertices: [V, 3] float32
        faces: [F, 3] int

    Returns:
        new_vertices: [V', 3] float32 (may have more vertices due to seam splits)
        new_faces: [F, 3] uint32
        uvs: [V', 2] float32 in [0, 1]
        vmapping: [V'] int — maps new vertex indices to original vertex indices
    """
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
    chart_options = xatlas.ChartOptions()
    chart_options.max_iterations = 0  # skip slow chart optimization (1/56th time, ~same quality)
    atlas.generate(chart_options=chart_options)
    vmapping, new_faces, uvs = atlas[0]

    new_vertices = vertices[vmapping]
    return new_vertices, new_faces, uvs, vmapping
