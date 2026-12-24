"""Turn a voxel mesh into a textured GLB scene."""

import math

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

from .geometry.nearest import NearestSurface
from .geometry.raster import rasterize_uv
from .geometry.remesh import remesh_narrow_band
from .geometry.voxels import sample_voxels

# Smaller loose parts are specks around the object.
MIN_PART_FACES = 64


def _bake(mesh, surface, vertices, faces, uvs, size):
    """Read the material of every texel from the voxels.

    Returns an image with six channels and the mask of the texels that belong to
    a face.
    """
    covered, weights = rasterize_uv(uvs, faces, size)
    mask = covered >= 0
    corners = vertices[faces[covered[mask].long()].long()]
    points = (corners * weights[mask].unsqueeze(2)).sum(dim=1)
    # Simplified faces cut corners. Their texels belong to the full mesh, which has the voxels.
    _, points = surface.query(points)
    points = (points + 0.5) * mesh.resolution
    device = points.device
    image = torch.zeros((size, size, mesh.materials.shape[1]), device=device)
    image[mask] = sample_voxels(
        mesh.materials.to(device), mesh.coords.to(device), mesh.resolution, points
    )
    return image.cpu().numpy(), mask.cpu().numpy()


def _material(image, mask, double_sided):
    """Pack the channels as glTF expects them."""
    image = np.clip(image * 255, 0, 255).astype(np.uint8)
    # Continue the colors beyond the charts, so that no seams show when the texture is filtered.
    outside = (~mask).astype(np.uint8)
    color = cv2.inpaint(np.ascontiguousarray(image[..., :3]), outside, 3, cv2.INPAINT_TELEA)
    metallic, roughness, alpha = (
        cv2.inpaint(np.ascontiguousarray(image[..., i]), outside, 1, cv2.INPAINT_TELEA)
        for i in (3, 4, 5)
    )
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.dstack([color, alpha])),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(
            np.dstack([np.zeros_like(metallic), roughness, metallic])
        ),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode="OPAQUE",
        doubleSided=double_sided,
    )


def _finish(mesh, surface, vertices, normals, faces, uvs, size, double_sided):
    image, mask = _bake(mesh, surface, vertices, faces, uvs, size)

    def turn(vectors):
        # The model has z up and glTF has y up.
        x, y, z = vectors.cpu().numpy().T
        return np.stack([x, z, -y], axis=1)

    uvs = uvs.cpu().numpy()
    return trimesh.Trimesh(
        vertices=turn(vertices),
        faces=faces.cpu().numpy(),
        vertex_normals=turn(normals),
        process=False,
        visual=trimesh.visual.TextureVisuals(
            # The first row of a texture is at the top.
            uv=np.stack([uvs[:, 0], 1 - uvs[:, 1]], axis=1),
            material=_material(image, mask, double_sided),
        ),
    )


def _drop_specks(mesh):
    """Remove loose parts with few faces, but never the largest part."""
    # `face_adjacency` leaves out the edges of more than two faces. With it, pieces of the
    # surface between such edges would count as loose, and the model would get holes.
    labels = trimesh.graph.connected_component_labels(
        mesh.edges_unique, node_count=len(mesh.vertices)
    )[mesh.faces[:, 0]]
    counts = np.bincount(labels)
    kept = counts >= MIN_PART_FACES
    kept[np.argmax(counts)] = True
    if not kept.all():
        mesh.update_faces(kept[labels])
        mesh.remove_unreferenced_vertices()


def export_on_cpu(mesh, target_faces, texture_size, device):
    """Simplify and unwrap on the CPU and bake on `device`. Used with the MLX backend."""
    import fast_simplification
    import xatlas

    from .geometry.orient import orient_faces

    clean = trimesh.Trimesh(mesh.vertices.numpy(), mesh.faces.numpy(), process=False)
    trimesh.repair.fill_holes(clean)
    clean.faces = orient_faces(clean.vertices, clean.faces)
    if target_faces < len(clean.faces):
        clean = trimesh.Trimesh(
            *fast_simplification.simplify(
                np.asarray(clean.vertices, dtype=np.float64),
                np.asarray(clean.faces),
                target_reduction=1 - target_faces / len(clean.faces),
            ),
            process=False,
        )
    # Join only vertices at the same place. Close but separate surfaces must stay separate.
    clean.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=7)
    clean.process(validate=True, merge_tex=True, merge_norm=True)
    if len(clean.faces) == 0:
        raise ValueError("Nothing is left of the model with this few faces. Ask for more faces.")
    _drop_specks(clean)
    trimesh.repair.fill_holes(clean)
    clean.faces = orient_faces(clean.vertices, clean.faces)
    clean.remove_unreferenced_vertices()

    origins, faces, uvs = xatlas.parametrize(
        clean.vertices.astype(np.float32), clean.faces.astype(np.uint32)
    )
    vertices, normals, faces, uvs = (
        torch.from_numpy(np.array(array, dtype=dtype)).to(device)
        for array, dtype in (
            (clean.vertices[origins], np.float32),
            (clean.vertex_normals[origins], np.float32),
            (faces, np.int32),
            (uvs, np.float32),
        )
    )
    surface = NearestSurface(mesh.vertices.to(device), mesh.faces.to(device))
    return _finish(mesh, surface, vertices, normals, faces, uvs, texture_size, double_sided=True)


def _unwrap_with_cumesh(cu):
    """Cut the mesh into charts on the GPU, then flatten and pack them with xatlas."""
    import xatlas

    cu.remove_degenerate_faces()
    cu.compute_charts(
        threshold_cone_half_angle_rad=math.radians(90),
        refine_iterations=0,
        global_iterations=1,
        smooth_strength=1,
    )
    count, _, origins, faces, vertex_offsets, face_offsets = cu.read_atlas_charts()
    vertices = cu.read()[0].cpu().numpy()
    origins, faces = origins.cpu().numpy(), faces.cpu().numpy()
    vertex_offsets, face_offsets = vertex_offsets.tolist(), face_offsets.tolist()

    atlas = xatlas.Atlas()
    for i in range(count):
        first = vertex_offsets[i]
        chart = faces[face_offsets[i] : face_offsets[i + 1]] - first
        atlas.add_mesh(
            vertices[origins[first : vertex_offsets[i + 1]]], chart.astype(np.uint32)
        )
    atlas.generate()
    parts, used = [], 0
    for i in range(count):
        chart_origins, chart_faces, chart_uvs = atlas.get_mesh(i)
        parts.append((
            origins[vertex_offsets[i] : vertex_offsets[i + 1]][chart_origins],
            chart_faces.astype(np.int32) + used,
            chart_uvs,
        ))
        used += len(chart_origins)
    return tuple(torch.from_numpy(np.concatenate(arrays)) for arrays in zip(*parts))


def export_on_cuda(mesh, target_faces, texture_size):
    """Rebuild the surface, simplify and unwrap on the GPU, as the official exporter does."""
    from cumesh import CuMesh

    device = mesh.vertices.device
    surface = NearestSurface(mesh.vertices, mesh.faces)
    # Leave room for the surface around voxels at the border of the grid.
    scale = (mesh.resolution + 3) / mesh.resolution
    vertices, faces = remesh_narrow_band(
        surface, torch.zeros(3, device=device), scale, mesh.resolution
    )
    # CuMesh does not take its memory from PyTorch, which has to give back what it keeps.
    torch.cuda.empty_cache()
    cu = CuMesh()
    cu.init(vertices.contiguous(), faces.contiguous())
    cu.simplify(target_faces)
    origins, faces, uvs = _unwrap_with_cumesh(cu)
    cu.compute_vertex_normals()
    origins = origins.to(device).long()
    vertices, normals = cu.read()[0][origins], cu.read_vertex_normals()[origins]
    return _finish(
        mesh, surface, vertices, normals, faces.to(device), uvs.to(device), texture_size,
        double_sided=False,
    )
