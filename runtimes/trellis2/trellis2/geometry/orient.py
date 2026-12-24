"""Give the faces of a mesh a consistent winding."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree


def _neighbors(vertices, faces):
    """Pairs of faces with a common edge, whether their windings clash there, and how
    much the surface bends from one to the other, from 1 (flat) to 3 (folded back).

    An edge of two faces counts before one of more, where several surfaces meet.
    """
    count = len(faces)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int64)
    forward = edges[:, 0] < edges[:, 1]
    keys = edges.min(axis=1) * len(vertices) + edges.max(axis=1)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    _, group, sizes = np.unique(keys, return_inverse=True, return_counts=True)
    crowded = (sizes > 2)[group]

    first, second = [], []
    for step in range(1, sizes.max(initial=0)):
        starts = np.flatnonzero(keys[step:] == keys[:-step])
        first.append(starts)
        second.append(starts + step)
    first, second = (np.concatenate([[], *rows]).astype(np.int64) for rows in (first, second))
    crowded = crowded[first]
    first, second = order[first], order[second]
    clash = forward[first] == forward[second]
    first, second = np.sort([first // 3, second // 3], axis=0)

    a, b, c = np.moveaxis(vertices[faces].astype(np.float64), 1, 0)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    cosine = (normals[first] * normals[second]).sum(axis=1)
    bend = 2 - np.where(clash, -cosine, cosine) + 2 * crowded

    # Two faces can have several edges in common. Keep the one where they bend least.
    pairs = first * count + second
    order = np.lexsort([bend, pairs])
    kept = order[np.concatenate([[True], np.diff(pairs[order]) > 0])[: len(order)]]
    kept = kept[first[kept] != second[kept]]
    return first[kept], second[kept], clash[kept], bend[kept]


def orient_faces(vertices, faces):
    """Flip faces so that neighbors agree and each connected part faces outwards.

    Some surfaces have no consistent winding, for example where an inner wall meets the
    outside. Faces then agree along a tree that crosses the sharpest edges last, so the
    windings change only there.
    """
    count = len(faces)
    if count == 0:
        return faces
    first, second, clash, bend = _neighbors(vertices, faces)
    tree = minimum_spanning_tree(coo_matrix((bend, (first, second)), shape=(count, count))).tocoo()
    pairs = np.minimum(tree.row, tree.col).astype(np.int64) * count + np.maximum(tree.row, tree.col)
    used = np.searchsorted(first * count + second, pairs)
    first, second, clash = first[used], second[used], clash[used]

    # Every face has two nodes, one as it is and one flipped. Neighbors are linked where
    # they agree, so the two consistent windings of a part become two separate components.
    links = (
        np.concatenate([first, first + count]),
        np.concatenate([second + clash * count, second + ~clash * count]),
    )
    graph = coo_matrix((np.ones(len(links[0]), dtype=np.int8), links), shape=(2 * count,) * 2)
    labels = connected_components(graph, directed=False)[1]
    plain, flipped = labels[:count], labels[count:]
    faces = np.where((plain > flipped)[:, None], faces[:, ::-1], faces)

    # A part that faces outwards has a positive volume.
    _, parts = np.unique(np.minimum(plain, flipped), return_inverse=True)
    corners = vertices[faces].astype(np.float64)
    middles = corners.mean(axis=1)
    sizes = np.bincount(parts)
    center = np.stack([np.bincount(parts, middles[:, i]) / sizes for i in range(3)], axis=1)
    a, b, c = np.moveaxis(corners - center[parts][:, None], 1, 0)
    volumes = np.bincount(parts, (a * np.cross(b, c)).sum(axis=1))
    return np.where((volumes < 0)[parts][:, None], faces[:, ::-1], faces)
