"""Carry the part's mask in every view over to the triangles of the model."""

import numpy as np

UNSEEN, PART, REST = range(3)
SAMPLES = 5
# How far behind the drawn surface a point may be and still count as visible.
TOLERANCE = 1e-3


def vote(labels):
    """The label that most columns of a row have, where UNSEEN only wins if it is alone.

    In a tie the label that appears later wins, as in upstream's compiled helper.
    """
    part, rest = labels == PART, labels == REST
    lead = part.sum(axis=1, dtype=np.int32) - rest.sum(axis=1, dtype=np.int32)
    is_part = (lead > 0) | ((lead == 0) & (part.argmax(axis=1) > rest.argmax(axis=1)))
    return np.where(labels.any(axis=1), np.where(is_part, PART, REST), UNSEEN).astype(np.uint8)


def look_up(points, view, mask):
    """PART or REST for every point that is visible in the view."""
    x, y, distance = view.project(points)
    side = len(mask)
    column, row = np.rint(x * (side - 1)).astype(np.int32), np.rint(y * (side - 1)).astype(np.int32)
    labels = np.full(len(points), UNSEEN, dtype=np.uint8)
    inside = np.flatnonzero((column >= 0) & (column < side) & (row >= 0) & (row < side))
    column, row = column[inside], row[inside]
    near = np.abs(view.depth[row, column] - distance[inside]) < TOLERANCE
    seen = inside[near & view.covered[row, column]]
    # Upstream rounds to another grid when it reads the mask than for the depth.
    column, row = [np.rint(axis[seen] * side).astype(np.int32).clip(0, side - 1) for axis in (x, y)]
    labels[seen] = np.where(mask[row, column], PART, REST)
    return labels


def label_triangles(triangles, views, masks):
    """UNSEEN, PART or REST for every triangle, from (count, 3, 3) corners in the views' space."""
    # Some points on every triangle, always the same ones for a model.
    random = np.random.RandomState(3)
    u, v = random.random_sample((2, len(triangles), SAMPLES, 1))
    folded = u + v > 1
    u[folded], v[folded] = 1 - u[folded], 1 - v[folded]
    points = u * triangles[:, None, 0] + v * triangles[:, None, 1] + (1 - u - v) * triangles[:, None, 2]
    points = points.reshape(-1, 3).astype(np.float32)
    seen = np.stack([look_up(points, view, mask) for view, mask in zip(views, masks, strict=True)], axis=1)
    return vote(vote(seen).reshape(-1, SAMPLES))
