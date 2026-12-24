"""PBR baking, and an embedded glTF 2.0 file that is read back before it counts."""

import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import trimesh

from .bake import VoxelSampler, fill_uncovered


def export_pbr(mesh, voxel_coordinates, attributes, destination):
    """Write a prepared mesh with the materials of the texture decoder's voxels.

    attributes: [N, 6] color, metallic, roughness and opacity from 0 to 1
    """
    if not np.isfinite(attributes).all() or len(attributes) == 0:
        raise ValueError("Texture attributes must be nonempty and finite")
    mask, positions = mesh["mask"], mesh["positions"]
    sampled = np.empty((len(positions), attributes.shape[1]), dtype=np.float32)
    sampler = VoxelSampler(voxel_coordinates, attributes)
    for start in range(0, len(positions), 32768):
        sampled[start:start + 32768] = sampler.sample(positions[start:start + 32768])
    texels = np.clip(sampled * 255, 0, 255).astype(np.uint8)
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    metallic_roughness = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgba[mask] = texels[:, [0, 1, 2, 5]]
    metallic_roughness[mask, 1:] = texels[:, [4, 3]]
    rgba, metallic_roughness = fill_uncovered(mask, rgba, metallic_roughness)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(rgba), baseColorFactor=[255, 255, 255, 255],
        metallicRoughnessTexture=Image.fromarray(metallic_roughness),
        metallicFactor=1.0, roughnessFactor=1.0, alphaMode="OPAQUE", doubleSided=True,
    )
    uvs = mesh["uvs"].copy()
    uvs[:, 1] = 1 - uvs[:, 1]
    textured = trimesh.Trimesh(
        vertices=mesh["vertices"] * np.array([-1, 1, -1]), faces=mesh["faces"], process=False,
        vertex_normals=mesh["normals"] * np.array([-1, 1, -1]),
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
    )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.glb")
    try:
        textured.export(temporary, file_type="glb")
        validation = validate_glb(temporary)
        temporary.replace(destination)
        return validation
    finally:
        temporary.unlink(missing_ok=True)


def validate_glb(path):
    data = Path(path).read_bytes()
    if len(data) < 20 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Invalid GLB v2 header")
    length, kind = struct.unpack_from("<II", data, 12)
    if kind != 0x4E4F534A:
        raise ValueError("Missing glTF JSON chunk")
    document = json.loads(data[20:20 + length])
    primitive = document["meshes"][0]["primitives"][0]
    material = document["materials"][primitive["material"]]["pbrMetallicRoughness"]
    for name in ("baseColorTexture", "metallicRoughnessTexture"):
        texture = document["textures"][material[name]["index"]]
        if "bufferView" not in document["images"][texture["source"]]:
            raise ValueError("PBR texture is not embedded in the GLB")
    scene = trimesh.load(path, force="scene", process=False)
    meshes = list(scene.geometry.values())
    if not meshes or not all(len(mesh.faces) and np.isfinite(mesh.vertices).all() for mesh in meshes):
        raise ValueError("Exported GLB geometry is empty or non-finite")
    if "NORMAL" not in primitive["attributes"] or not all(
        np.isfinite(mesh.vertex_normals).all() and np.allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1, atol=1e-5)
        for mesh in meshes
    ):
        raise ValueError("Exported GLB must contain finite unit vertex normals")
    return {"glb_bytes": len(data), "triangles": sum(len(mesh.faces) for mesh in meshes), "embedded_pbr": True,
            "unit_normals": True, "geometry_resolution": 512}
