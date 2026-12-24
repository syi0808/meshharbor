"""Closest points on a triangle mesh, in plain PyTorch."""

import torch

BRANCHES = 8


def _spread_bits(values):
    """Put two zero bits after each of the lowest 21 bits."""
    for shift, mask in (
        (32, 0x1F00000000FFFF),
        (16, 0x1F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        values = (values | (values << shift)) & mask
    return values


def _dot(a, b):
    return (a * b).sum(dim=-1)


def closest_on_triangles(points, corners):
    """Closest point to each point on the triangle in the same row."""
    a, b, c = corners.unbind(dim=1)
    ab, ac, ap = b - a, c - a, points - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    d3, d4 = d1 - _dot(ab, ab), d2 - _dot(ab, ac)
    d5, d6 = d1 - _dot(ab, ac), d2 - _dot(ac, ac)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    def ratio(top, bottom):
        # The bottom is zero only for degenerate triangles.
        return top / torch.where(bottom == 0, 1.0, bottom)

    # Inside the face, then the edges and corners that override it.
    total = va + vb + vc
    v, w = ratio(vb, total), ratio(vc, total)
    along = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    edge = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    v, w = torch.where(edge, 1 - along, v), torch.where(edge, along, w)
    edge = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    v, w = torch.where(edge, 0.0, v), torch.where(edge, ratio(d2, d2 - d6), w)
    edge = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    v, w = torch.where(edge, ratio(d1, d1 - d3), v), torch.where(edge, 0.0, w)
    corner = (d6 >= 0) & (d5 <= d6)
    v, w = torch.where(corner, 0.0, v), torch.where(corner, 1.0, w)
    corner = (d3 >= 0) & (d4 <= d3)
    v, w = torch.where(corner, 1.0, v), torch.where(corner, 0.0, w)
    corner = (d1 <= 0) & (d2 <= 0)
    v, w = torch.where(corner, 0.0, v), torch.where(corner, 0.0, w)
    return a + v.unsqueeze(1) * ab + w.unsqueeze(1) * ac


class NearestSurface:
    """Answers closest-point queries against one mesh.

    Triangles are sorted along a Morton curve and every eight neighbors share a
    bounding box, level by level. A query walks down all boxes at once and drops
    those that are farther away than the best distance known so far.
    """

    def __init__(self, vertices, faces, budget=1 << 21):
        corners = vertices.float()[faces.long()]
        self.budget = budget
        self.origin = corners.amin(dim=(0, 1))
        self.scale = (2**20) / (corners.amax(dim=(0, 1)) - self.origin).max().clamp(min=1e-20)
        self.codes, order = torch.sort(self._codes(corners.mean(dim=1)))
        self.corners = corners[order]
        low, high = self.corners.amin(dim=1), self.corners.amax(dim=1)
        self.levels = [(low, high)]
        while len(low) > BRANCHES:
            # Repeat the last box so that every parent has all its children.
            padding = -len(low) % BRANCHES
            low = torch.cat([low, low[-1:].expand(padding, -1)])
            high = torch.cat([high, high[-1:].expand(padding, -1)])
            low = low.reshape(-1, BRANCHES, 3).amin(dim=1)
            high = high.reshape(-1, BRANCHES, 3).amax(dim=1)
            self.levels.append((low, high))

    def _codes(self, points):
        cells = ((points - self.origin) * self.scale).long().clamp(0, 2**21 - 1)
        x, y, z = _spread_bits(cells).unbind(dim=1)
        return (x << 2) | (y << 1) | z

    def query(self, points):
        """Distance to the surface and the closest point on it, for each point."""
        points = points.float()
        order = torch.argsort(self._codes(points))
        closest = torch.empty_like(points)
        for rows in torch.split(order, max(1, self.budget // 128)):
            closest[rows] = self._search(points[rows])
        return (points - closest).norm(dim=1), closest

    def _search(self, points):
        # The triangles nearby on the curve give the first bound.
        slots = torch.searchsorted(self.codes, self._codes(points)).unsqueeze(1)
        slots = (slots + torch.arange(-2, 2, device=points.device)).clamp(0, len(self.codes) - 1)
        near = points.repeat_interleave(slots.shape[1], dim=0)
        closest = closest_on_triangles(near, self.corners[slots.reshape(-1)])
        first, winners = (near - closest).square().sum(dim=1).reshape(slots.shape).min(dim=1)
        rows = torch.arange(len(points), device=points.device)
        closest = closest.reshape(-1, slots.shape[1], 3)[rows, winners]
        best = first

        queries = torch.arange(len(points), device=points.device)
        nodes = torch.zeros_like(queries)
        branches = torch.arange(BRANCHES, device=points.device)
        for depth, (low, high) in enumerate(reversed(self.levels)):
            if depth == 0:
                queries = queries.repeat_interleave(len(low))
                nodes = torch.arange(len(low), device=points.device).repeat(len(points))
            else:
                if len(queries) * BRANCHES > self.budget and len(points) > 1:
                    # Too many open boxes for one pass.
                    half = len(points) // 2
                    return torch.cat([self._search(points[:half]), self._search(points[half:])])
                queries = queries.repeat_interleave(BRANCHES)
                nodes = (nodes.unsqueeze(1) * BRANCHES + branches).reshape(-1)
                real = nodes < len(low)
                queries, nodes = queries[real], nodes[real]
            position = points[queries]
            box_low, box_high = low[nodes], high[nodes]
            outside = (box_low - position).clamp(min=0) + (position - box_high).clamp(min=0)
            near = outside.square().sum(dim=1)
            # The farthest corner of a box is a bound for everything inside it.
            far = torch.maximum(position - box_low, box_high - position).square().sum(dim=1)
            best = best.scatter_reduce(0, queries, far, "amin")
            open_boxes = near <= best[queries]
            queries, nodes = queries[open_boxes], nodes[open_boxes]

        found = closest_on_triangles(points[queries], self.corners[nodes])
        distance = (points[queries] - found).square().sum(dim=1)
        least = first.scatter_reduce(0, queries, distance, "amin")
        # One triangle per query. Writing several would mix their coordinates on a GPU.
        winners = (distance == least[queries]) & (distance < first[queries])
        winners = torch.nonzero(winners).squeeze(1)
        chosen = torch.full((len(points),), -1, device=points.device)
        chosen = chosen.scatter_reduce(0, queries[winners], winners, "amax")
        return torch.where((chosen >= 0).unsqueeze(1), found[chosen.clamp(min=0)], closest)
