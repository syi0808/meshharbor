"""Rasterize triangles in UV space.

The baker needs to know which triangle covers the center of each texel and where
in the triangle that center lies. This is plain PyTorch, so it runs on every
device. Memory is bounded by the size of a chunk, not by the size of the mesh.
"""

import torch

# Texel fractions that vertices are rounded to. Coverage is then decided with
# integers, so that a texel on a shared edge belongs to exactly one triangle.
SUBTEXELS = 256


def _spans(counts, budget):
    """Split items into runs whose counts add up to about `budget`."""
    ends = torch.cumsum(counts, dim=0)
    total = int(ends[-1]) if len(ends) else 0
    start, used = 0, 0
    while used < total:
        end = int(torch.searchsorted(ends, used + budget, right=True))
        end = max(end, start + 1)
        yield start, end
        start, used = end, int(ends[end - 1])


def _expand(counts):
    """For items with counts [2, 3] return owners [0, 0, 1, 1, 1] and positions [0, 1, 0, 1, 2]."""
    owners = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    first = torch.cumsum(counts, dim=0) - counts
    return owners, torch.arange(len(owners), device=counts.device) - first[owners]


def _edges(corners, x, y):
    """Doubled areas of the triangles between a point and each edge opposite to a corner."""
    values = []
    for corner in range(3):
        a, b = corners[:, (corner + 1) % 3], corners[:, (corner + 2) % 3]
        values.append((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0]))
    return torch.stack(values, dim=1)


def rasterize_uv(uvs, faces, size, budget=1 << 22):
    """Find the face and the barycentric weights at every texel center.

    Row `r` and column `c` of the result look at `u = (c + 0.5) / size` and
    `v = (r + 0.5) / size`. Returns the face index of each texel, -1 where there
    is none, and the weights of the three corners in the order of the face. If
    faces overlap, the last one wins. Zero-area faces cover nothing.
    """
    device = uvs.device
    corners = torch.round(uvs[faces.long()] * (size * SUBTEXELS)).long()
    a, b, c = corners.unbind(dim=1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    # Edge values are positive inside once clockwise faces are mirrored.
    sign = torch.sign(area)

    # A shared edge runs in opposite directions in its two faces, so this picks one of them.
    owns_edge = []
    for corner in range(3):
        step = (corners[:, (corner + 2) % 3] - corners[:, (corner + 1) % 3]) * sign.unsqueeze(1)
        owns_edge.append((step[:, 1] > 0) | ((step[:, 1] == 0) & (step[:, 0] < 0)))
    least = 1 - torch.stack(owns_edge, dim=1).long()

    # First and last texel whose center can be inside the bounds of the face.
    half = SUBTEXELS // 2
    low = -torch.div(half - corners.amin(dim=1), SUBTEXELS, rounding_mode="floor")
    high = torch.div(corners.amax(dim=1) - half, SUBTEXELS, rounding_mode="floor")
    low, high = low.clamp(min=0), high.clamp(max=size - 1)
    extent = (high - low + 1).clamp(min=0) * (sign != 0).unsqueeze(1)
    kept = torch.nonzero(extent.prod(dim=1) > 0).squeeze(1)

    covered = torch.full((size * size,), -1, dtype=torch.int32, device=device)
    for start, end in _spans(extent[kept, 1], budget):
        owners, row = _expand(extent[kept[start:end], 1])
        row_face = kept[start:end][owners]
        for first, last in _spans(extent[row_face, 0], budget):
            owners, column = _expand(extent[row_face[first:last], 0])
            face = row_face[first:last][owners]
            x = low[face, 0] + column
            y = low[face, 1] + row[first:last][owners]
            edges = _edges(corners[face], x * SUBTEXELS + half, y * SUBTEXELS + half)
            inside = (edges * sign[face].unsqueeze(1) >= least[face]).all(dim=1)
            texel = (y * size + x)[inside]
            covered.scatter_reduce_(0, texel, face[inside].int(), "amax")

    weights = torch.zeros((size * size, 3), device=device)
    texels = torch.nonzero(covered >= 0).squeeze(1)
    for part in torch.split(texels, budget):
        face = covered[part].long()
        x, y = part % size, torch.div(part, size, rounding_mode="floor")
        edges = _edges(corners[face], x * SUBTEXELS + half, y * SUBTEXELS + half)
        weights[part] = edges.float() / area[face].float().unsqueeze(1)
    return covered.reshape(size, size), weights.reshape(size, size, 3)
