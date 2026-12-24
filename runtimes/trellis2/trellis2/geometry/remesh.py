"""Hole filling and remeshing in plain PyTorch.

Both follow the CUDA functions of the same purpose in CuMesh.
"""

import itertools

import torch

from .voxels import VoxelIndex, edge_quads


def fill_holes(vertices, faces, max_perimeter):
    """Close every simple boundary loop that is shorter than `max_perimeter`.

    The loop gets one new vertex in its middle and one triangle per edge.
    """
    if len(faces) == 0:
        return vertices, faces
    triangles = faces.long()
    # Half edges run against the winding of their face, as the new faces must.
    half_edges = triangles[:, [1, 0, 2, 1, 0, 2]].reshape(-1, 2)
    keys = half_edges.amin(dim=1) * len(vertices) + half_edges.amax(dim=1)
    _, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    boundary = half_edges[counts[inverse] == 1]
    if len(boundary) == 0:
        return vertices, faces

    # Work with the few vertices on boundaries only.
    border, ends = torch.unique(boundary, return_inverse=True)
    ends = ends.reshape(-1, 2)
    degree = torch.bincount(ends.reshape(-1), minlength=len(border))
    # Edges are joined where exactly two of them meet.
    simple = degree == 2
    labels = torch.arange(len(ends), device=ends.device)
    while True:
        lowest = torch.full((len(border),), len(ends), device=ends.device)
        lowest = lowest.scatter_reduce(0, ends.reshape(-1), labels.repeat_interleave(2), "amin")
        reach = torch.where(simple[ends], lowest[ends], len(ends)).amin(dim=1)
        updated = torch.minimum(labels, reach)
        updated = updated[updated]
        if torch.equal(updated, labels):
            break
        labels = updated

    _, loops = torch.unique(labels, return_inverse=True)
    count = int(loops.max()) + 1
    starts, stops = vertices[boundary[:, 0]], vertices[boundary[:, 1]]
    lengths = (stops - starts).norm(dim=1)
    perimeters = torch.zeros(count, device=vertices.device).scatter_add(0, loops, lengths)
    # The component is a closed loop if each of its vertices has two of its edges.
    pairs = (loops.unsqueeze(1) * len(border) + ends).reshape(-1)
    pairs, uses = torch.unique(pairs, return_counts=True)
    is_open = torch.zeros(count, dtype=torch.int32, device=ends.device)
    is_open = is_open.scatter_reduce(0, pairs // len(border), (uses < 2).int(), "amax")
    filled = (perimeters < max_perimeter) & (is_open == 0)
    kept = filled[loops]
    if not kept.any():
        return vertices, faces

    new_ids = torch.cumsum(filled, dim=0) - 1
    boundary, loops = boundary[kept], new_ids[loops[kept]]
    middles = (starts[kept] + stops[kept]) / 2
    centers = torch.zeros((int(filled.sum()), 3), device=vertices.device, dtype=vertices.dtype)
    centers = centers.index_add(0, loops, middles)
    centers = centers / torch.bincount(loops).unsqueeze(1)
    caps = torch.cat([boundary, (loops + len(vertices)).unsqueeze(1)], dim=1)
    return torch.cat([vertices, centers]), torch.cat([faces, caps.to(faces.dtype)])


def remesh_narrow_band(surface, center, scale, resolution, band=1.0):
    """Wrap a mesh in a closed surface at `band` voxels from it, by dual contouring.

    `surface` is the `NearestSurface` of the mesh. The grid has `resolution`
    voxels along each side of a cube with the given center and size.
    """
    device = center.device
    offset = band * scale / resolution
    corners = torch.tensor(list(itertools.product((0, 1), repeat=3)), device=device)

    size = resolution
    while size > 32:
        if size % 2:
            raise ValueError(f"The remesh resolution {resolution} cannot be halved down to 32.")
        size //= 2
    line = torch.arange(size, device=device)
    coords = torch.cartesian_prod(line, line, line)
    while True:
        points = ((coords + 0.5) / size - 0.5) * scale + center
        distance = (surface.query(points)[0] - offset).abs()
        # Slightly more than half the diagonal of a voxel.
        coords = coords[distance < 0.87 * scale / size]
        if size == resolution:
            break
        size *= 2
        coords = (coords.unsqueeze(1) * 2 + corners).reshape(-1, 3)

    side = resolution + 1
    keys = coords.unsqueeze(1) + corners
    keys = ((keys[..., 0] * side + keys[..., 1]) * side + keys[..., 2]).reshape(-1)
    grid = torch.unique(keys)
    grid = torch.stack([grid // side**2, grid // side % side, grid % side], dim=1)
    # Negative inside the band.
    values = surface.query((grid / resolution - 0.5) * scale + center)[0] - offset
    index = VoxelIndex(grid, side)

    total = torch.zeros((len(coords), 3), device=device)
    count = torch.zeros((len(coords), 1), device=device)
    directions = torch.zeros((len(coords), 3), dtype=torch.int8, device=device)
    for axis in range(3):
        step = torch.eye(3, dtype=torch.long, device=device)[axis]
        for sides in itertools.product((0, 1), repeat=2):
            start = torch.tensor(sides[:axis] + (0,) + sides[axis:], device=device)
            before = values[index.find(coords + start)]
            after = values[index.find(coords + start + step)]
            crossed = (before < 0) != (after < 0)
            along = torch.where(crossed, -before / torch.where(crossed, after - before, 1.0), 0.0)
            point = coords + start + along.unsqueeze(1) * step
            total += torch.where(crossed.unsqueeze(1), point, 0.0)
            count += crossed.unsqueeze(1)
            if sides == (1, 1):
                sign = torch.where(before < 0, 1, -1)
                directions[:, axis] = torch.where(crossed, sign, 0).to(torch.int8)
    dual = torch.where(count > 0, total / count.clamp(min=1), coords + 0.5)

    quads, voxel, axis = edge_quads(coords, resolution, directions != 0)
    outward = (directions[voxel, axis] == 1).unsqueeze(1)
    used, quads = torch.unique(quads, return_inverse=True)
    vertices = (dual[used] / resolution - 0.5) * scale + center
    faces = torch.where(outward, quads[:, [0, 2, 1, 0, 3, 2]], quads[:, [0, 1, 2, 0, 2, 3]])
    return vertices, faces.reshape(-1, 3).int()
