"""Turns predicted edges into triangles that close a surface.

The filling of rings of edges comes from LoHhhha/LATO.2 (MIT). A prediction nearly always
leaves a few defects behind that, which `close` repairs. The checks are those of the engine.
"""

from collections import Counter

import numpy as np

from .errors import Rejected

MAX_RING_SIZE = 12
MAX_TRIANGLES = 500_000
# Good predictions have less than a hundredth of crowded edges.
MAX_CROWDED = 0.05
# Most predictions need less than a hundredth. Thin parts can lack much of one side: a dragon
# whose wings did needed 14%, and looked right afterwards.
MAX_PATCHED = 0.2
# The best triangles for a larger hole take too long to find.
MAX_HOLE_SIZE = 64


def _shortest_open_ring(
    u: int, v: int, open_nbr: list[set], nbr: list[set], max_size: int
) -> list[int] | None:
    # Shortest cycle of 4..max_size vertices through the open edge (u, v) that
    # only walks open edges. Vertices adjacent to both u and v would put a chord
    # on any such cycle, so they are excluded up front.
    blocked = nbr[u] & nbr[v]
    parent = {v: -1}
    frontier = [v]
    for _ in range(max_size - 1):
        reached = []
        for x in frontier:
            for y in open_nbr[x]:
                if y in parent or y in blocked:
                    continue
                if y == u:
                    if x == v:
                        continue  # the edge (u, v) itself
                    ring = [u]
                    while x != -1:
                        ring.append(x)
                        x = parent[x]
                    return ring
                parent[y] = x
                reached.append(y)
        if not reached:
            break
        frontier = reached
    return None


def _is_chordless(ring: list[int], nbr: list[set]) -> bool:
    n = len(ring)
    for i in range(n - 2):
        nbr_i = nbr[ring[i]]
        # ring[0] and ring[-1] are ring-adjacent, not a chord
        for j in range(i + 2, n - 1 if i == 0 else n):
            if ring[j] in nbr_i:
                return False
    return True


def _min_area_triangulation(ring: list[int], verts: np.ndarray) -> list[list[int]]:
    # Minimum-area triangulation of a closed 3D vertex ring (O(n^3) DP). The cost
    # is (number of zero-area triangles, total area) so that collinear ring
    # vertices do not yield degenerate faces unless unavoidable.
    n = len(ring)
    p = np.asarray(verts, dtype=np.float64)[ring]
    d = p[None, :, :] - p[:, None, :]  # d[i, k] = p[k] - p[i]
    area = 0.5 * np.linalg.norm(
        np.cross(d[:, :, None, :], d[:, None, :, :]), axis=-1
    )  # area[i, k, j] of triangle (i, k, j)
    eps = 1e-9 * float(np.sum(np.ptp(p, axis=0) ** 2))
    area = area.tolist()
    cost = [[(0, 0.0)] * n for _ in range(n)]
    split = [[-1] * n for _ in range(n)]
    for span in range(2, n):
        for i in range(n - span):
            j = i + span
            best = None
            for k in range(i + 1, j):
                a = area[i][k][j]
                c = (
                    cost[i][k][0] + cost[k][j][0] + (a <= eps),
                    cost[i][k][1] + cost[k][j][1] + a,
                )
                if best is None or c < best:
                    best = c
                    split[i][j] = k
            cost[i][j] = best
    tris = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = split[i][j]
        tris.append([ring[i], ring[k], ring[j]])
        stack.append((i, k))
        stack.append((k, j))
    return tris


def _triangulate_open_rings(adj: np.ndarray, faces: np.ndarray, verts: np.ndarray, max_ring_size: int) -> np.ndarray:
    # Hole filling on open edges, i.e. predicted edges with fewer than two
    # incident faces (boundary edges and face-less wire edges). Chordless rings
    # of 4..max_ring_size open edges are triangulated, smallest rings first, and
    # face counts are updated after every fill so no edge is closed twice.
    empty = np.empty((0, 3), dtype=np.int32)
    num = int(adj.shape[0])
    if num < 4 or max_ring_size < 4:
        return empty
    nbr = [set(np.nonzero(adj[v])[0].tolist()) for v in range(num)]
    count: dict[tuple[int, int], int] = {}
    for a, b, c in faces.tolist():
        for x, y in ((a, b), (b, c), (c, a)):
            key = (x, y) if x < y else (y, x)
            count[key] = count.get(key, 0) + 1
    open_nbr: list[set] = [set() for _ in range(num)]
    open_edges = []
    for u in range(num):
        for v in sorted(nbr[u]):
            if v > u and count.get((u, v), 0) < 2:
                open_edges.append((u, v))
                open_nbr[u].add(v)
                open_nbr[v].add(u)

    new_faces: list[list[int]] = []
    for size in range(4, max_ring_size + 1):
        for u, v in open_edges:
            # a face-less edge can border two rings, hence the loop
            while count.get((u, v), 0) < 2:
                ring = _shortest_open_ring(u, v, open_nbr, nbr, size)
                if ring is None or not _is_chordless(ring, nbr):
                    break
                for tri in _min_area_triangulation(ring, verts):
                    new_faces.append(tri)
                    for x, y in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                        key = (x, y) if x < y else (y, x)
                        count[key] = count.get(key, 0) + 1
                        nbr[x].add(y)
                        nbr[y].add(x)
                        if count[key] >= 2:
                            open_nbr[x].discard(y)
                            open_nbr[y].discard(x)
    if not new_faces:
        return empty
    return np.asarray(new_faces, dtype=np.int32)


def _sides(face):
    a, b, c = face
    return (min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))


def _areas(vertices, faces):
    a, b, c = (vertices[faces[:, corner]].astype(np.float64) for corner in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def _thin_out(faces, vertices):
    """Remove triangles until no edge has more than two. Returns None if too many edges do.

    Three edges can form a triangle that is not on the surface. Of the triangles at crowded
    edges, the one goes first that opens the fewest other edges, and of these the largest.
    """
    uses = Counter(side for face in faces for side in _sides(face))
    crowded = {side for side, count in uses.items() if count > 2}
    if len(crowded) > MAX_CROWDED * len(uses):
        return None
    around = {side: set() for side in crowded}
    for face in faces:
        for side in _sides(face):
            if side in crowded:
                around[side].add(face)
    touching = sorted(set().union(*around.values()))
    area = dict(zip(touching, _areas(vertices, np.array(touching)).tolist()))
    removed = set()

    def rank(face):
        counts = [uses[side] for side in _sides(face)]
        return sum(count <= 2 for count in counts), -sum(count > 2 for count in counts), -area[face], face

    while crowded:
        face = min(set().union(*(around[side] for side in crowded)), key=rank)
        removed.add(face)
        for side in _sides(face):
            uses[side] -= 1
            around.get(side, set()).discard(face)
            if uses[side] <= 2:
                crowded.discard(side)
    return [face for face in faces if face not in removed]


def edges_to_faces(edges, vertices):
    """The triangles of (E, 2) predicted edges, and triangles that close small rings of open edges."""
    count = len(vertices)
    adjacent = np.zeros((count, count), dtype=bool)
    adjacent[edges[:, 0], edges[:, 1]] = True
    adjacent[edges[:, 1], edges[:, 0]] = True
    faces, crowded = [], False
    for u, v in edges.tolist():
        common = np.flatnonzero(adjacent[u] & adjacent[v])
        crowded |= len(common) > 2
        faces.extend((u, v, w) for w in common[common > v].tolist())
        if len(faces) > MAX_TRIANGLES:
            raise Rejected(f"The predicted edges form more than {MAX_TRIANGLES} triangles.")
    thinned = _thin_out(faces, vertices) if crowded else faces
    faces = np.array(faces if thinned is None else thinned, dtype=np.int64).reshape(-1, 3)
    if thinned is None:
        return faces
    return np.concatenate([faces, _triangulate_open_rings(adjacent, faces, vertices, MAX_RING_SIZE)])


def _wind(faces):
    """Whether to turn each triangle over so that neighbors agree, the connected parts, and
    the pairs of neighbors that do not agree either way."""
    corners = faces.tolist()
    # The triangles at each edge, and whether each of them runs along it upwards.
    edges = {}
    for face, corner in enumerate(corners):
        for u, v in zip(corner, corner[1:] + corner[:1]):
            edges.setdefault((min(u, v), max(u, v)), []).append((face, u < v))
    neighbors = [[] for _ in corners]
    for around in edges.values():
        if len(around) == 2:
            (first, first_up), (second, second_up) = around
            neighbors[first].append((second, first_up == second_up))
            neighbors[second].append((first, first_up == second_up))
    turned, parts, disagreeing = [None] * len(corners), [], set()
    for start in range(len(corners)):
        if turned[start] is not None:
            continue
        turned[start] = False
        part = [start]
        for face in part:
            for neighbor, opposed in neighbors[face]:
                if turned[neighbor] is None:
                    turned[neighbor] = turned[face] ^ opposed
                    part.append(neighbor)
                elif turned[neighbor] != turned[face] ^ opposed:
                    disagreeing.add((min(face, neighbor), max(face, neighbor)))
        parts.append(np.array(part))
    return np.array(turned, dtype=bool), parts, disagreeing


def _agreeing(faces):
    """Wind the triangles alike, without the ones that connect one side with the other."""
    turned, _, disagreeing = _wind(faces)
    removed = set()
    while disagreeing:
        counts = Counter(face for pair in disagreeing for face in pair)
        face = max(counts, key=lambda face: (counts[face], face))
        removed.add(face)
        disagreeing = {pair for pair in disagreeing if face not in pair}
    faces = np.where(turned[:, None], faces[:, [0, 2, 1]], faces)
    return np.delete(faces, sorted(removed), axis=0)


def _boundary_rings(faces):
    """The edges with one triangle as rings that run against the triangles, short ones first."""
    ways = {way for a, b, c in faces.tolist() for way in ((a, b), (b, c), (c, a))}
    following = {}
    for u, v in ways:
        if (v, u) not in ways:
            following.setdefault(v, set()).add(u)
    # Every vertex has as many ways in as out, so there is always a way back.
    for start in sorted(following):
        while following[start]:
            before, queue = {start: None}, [start]
            for x in queue:
                if x != start and start in following[x]:
                    break
                for y in sorted(following[x] - before.keys()):
                    before[y] = x
                    queue.append(y)
            ring = []
            while x is not None:
                ring.append(x)
                x = before[x]
            ring.reverse()
            for x, y in zip(ring, ring[1:] + ring[:1]):
                following[x].discard(y)
            yield ring


def _separate_fans(vertices, faces):
    """Give each of the surfaces that touch in one vertex its own copy of it."""
    corners = {}
    for face, corner in enumerate(faces.tolist()):
        for side in _sides(corner):
            corners.setdefault(side, []).append(face)
    # Triangles are in the same fan of a vertex if they share an edge at it.
    joined = {}
    for (u, v), around in corners.items():
        for vertex in (u, v):
            for face, other in zip(around, around[1:]):
                joined.setdefault((vertex, face), []).append(other)
                joined.setdefault((vertex, other), []).append(face)
    faces, copies = faces.copy(), []
    seen, met = set(), set()
    for face, corner in enumerate(faces.tolist()):
        for vertex in corner:
            if (vertex, face) in seen:
                continue
            seen.add((vertex, face))
            fan = [face]
            for member in fan:
                for other in joined.get((vertex, member), ()):
                    if (vertex, other) not in seen:
                        seen.add((vertex, other))
                        fan.append(other)
            if vertex in met:
                rows = faces[fan]
                rows[rows == vertex] = len(vertices) + len(copies)
                faces[fan] = rows
                copies.append(vertex)
            met.add(vertex)
    return np.concatenate([vertices, vertices[copies]]), faces


def close(vertices, faces):
    """Close the holes that are left, and separate parts that touch in a vertex.

    Also returns the share of the surface that this made up, and raises Rejected if it is large.
    """
    uses = Counter(side for face in faces.tolist() for side in _sides(face))
    crowded = sum(count > 2 for count in uses.values())
    if crowded:
        raise Rejected(f"{crowded} of the {len(uses)} predicted edges have more than two triangles.")
    faces = _agreeing(faces)
    uses = Counter(side for face in faces.tolist() for side in _sides(face))
    known = {tuple(sorted(face)) for face in faces.tolist()}
    patches, centers, loose = [], [], set()
    for ring in _boundary_rings(faces):
        if tuple(sorted(ring)) in known:
            # A triangle on its own is no surface.
            loose.add(tuple(sorted(ring)))
            continue
        patch = _min_area_triangulation(ring, vertices) if len(ring) <= MAX_HOLE_SIZE else []
        outline = {(min(side), max(side)) for side in zip(ring, ring[1:] + ring[:1])}
        if not patch or any(uses[side] for face in patch for side in _sides(face) if side not in outline):
            # A diagonal may be an edge of the surface already. Spokes to a new vertex are not.
            center = len(vertices) + len(centers)
            centers.append(vertices[ring].mean(axis=0))
            patch = [[u, v, center] for u, v in zip(ring, ring[1:] + ring[:1])]
        uses.update(side for face in patch for side in _sides(face))
        patches += patch
    if centers:
        vertices = np.concatenate([vertices, np.array(centers, dtype=vertices.dtype)])
    if loose:
        faces = faces[[tuple(sorted(face)) not in loose for face in faces.tolist()]]
    share = 0.0
    if patches:
        patches = np.array(patches)
        patched, kept = _areas(vertices, patches).sum(), _areas(vertices, faces).sum()
        share = float(patched / max(patched + kept, 1e-300))
        if share > MAX_PATCHED:
            raise Rejected(f"The predicted mesh has holes of {share:.0%} of its surface.")
        faces = np.concatenate([faces, patches])
    return *compact(*_separate_fans(vertices, faces)), share


def compact(vertices, faces):
    """Drop the vertices that no face uses."""
    used, faces = np.unique(faces, return_inverse=True)
    return vertices[used], faces.reshape(-1, 3)


def closed_faces(vertices, faces, diagonal=None):
    """Return the faces with outward winding, or raise Rejected if they do not close a surface.

    These are the checks that the engine runs on the result, on the FP32 values it reads:
    `orient_closed_mesh` in lato2.rs and `validate_remesh_response` in retopology.rs. It
    measures small triangles against the diagonal of the source's bounds, which for an image
    are the bounds of the result.
    """
    if len(faces) < 4:
        raise Rejected(f"The predicted edges form only {len(faces)} triangles.")
    if not np.isfinite(vertices).all():
        raise Rejected("The predicted mesh has positions that are not finite.")
    if (faces == np.roll(faces, 1, axis=1)).any():
        raise Rejected("The predicted mesh has a triangle that repeats a vertex.")
    _check_edges(faces)
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise Rejected("The predicted mesh has duplicate triangles.")
    if diagonal is None:
        diagonal = np.sqrt(np.sum(np.ptp(vertices, axis=0) ** 2, dtype=np.float32))
    a, b, c = (vertices[faces[:, corner]] for corner in range(3))
    scale = np.float32(1) / np.float32(diagonal)
    normals = np.cross((b - a) * scale, (c - a) * scale)
    if not (np.sum(normals * normals, axis=1) > 1e-16).all():
        raise Rejected("The predicted mesh has a triangle without an area.")
    faces = _oriented(vertices.astype(np.float64), faces)
    _check_fans(faces, len(vertices))
    return faces


def _check_edges(faces):
    sides = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1)
    _, uses = np.unique(sides, axis=0, return_counts=True)
    boundary, crowded = int((uses == 1).sum()), int((uses > 2).sum())
    if boundary or crowded:
        raise Rejected(f"The predicted mesh is not closed: {len(faces)} triangles with {boundary} "
                       f"boundary edges and {crowded} non-manifold edges.")


def _oriented(vertices, faces):
    """Give each connected part one winding, with its normals to the outside."""
    turned, parts, disagreeing = _wind(faces)
    if disagreeing:
        raise Rejected("The predicted mesh has no consistent inside and outside.")
    a, b, c = (vertices[faces[:, corner]] for corner in range(3))
    volumes = np.sum(a * np.cross(b, c), axis=1)
    for part in parts:
        volume = np.sum(np.where(turned[part], -volumes[part], volumes[part]))
        if abs(volume) <= 1e-12:
            raise Rejected("The predicted mesh has a part without a volume.")
        turned[part] ^= volume < 0
    return np.where(turned[:, None], faces[:, [0, 2, 1]], faces)


def _check_fans(faces, count):
    """Two parts of a surface may not touch in a single vertex."""
    following = [{} for _ in range(count)]
    for a, b, c in faces.tolist():
        following[a][b], following[b][c], following[c][a] = c, a, b
    for around in following:
        start = current = next(iter(around))
        steps = 0
        while True:
            current = around[current]
            steps += 1
            if current == start:
                break
        if steps != len(around):
            raise Rejected("The predicted mesh touches itself in a vertex.")
