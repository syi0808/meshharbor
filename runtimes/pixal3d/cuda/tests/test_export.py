import json
import struct

import numpy as np
import pytest
import trimesh

from pixalcuda.bake import VoxelSampler, fill_uncovered
from pixalcuda.export import export_pbr, validate_glb
from pixalcuda.mesh_worker import MeshOptions, prepare_mesh


@pytest.fixture
def materials():
    """Voxels on a coarse grid. The color is the position; metallic is 0.3 and roughness 0.7."""
    axis = np.linspace(0, 511, 8).astype(np.int32)
    coordinates = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    attributes = np.ones((len(coordinates), 6), dtype=np.float32)
    attributes[:, :3] = coordinates / 511
    attributes[:, 3:5] = 0.3, 0.7
    return coordinates, attributes


def test_glb_embeds_both_images_and_the_normals(tmp_path, sphere_voxels, materials):
    mesh = prepare_mesh(*sphere_voxels, MeshOptions(16, 200, 256))
    destination = tmp_path / "result.glb"
    report = export_pbr(mesh, *materials, destination)
    assert report["embedded_pbr"] and report["triangles"] == len(mesh["faces"])
    assert validate_glb(destination) == report
    assert [path.name for path in tmp_path.iterdir()] == ["result.glb"]

    loaded, = trimesh.load(destination, force="scene", process=False).geometry.values()
    flip = np.array([-1, 1, -1])
    np.testing.assert_allclose(loaded.vertices, mesh["vertices"] * flip, atol=1e-7)
    np.testing.assert_allclose(loaded.vertex_normals, mesh["normals"] * flip, atol=1e-6)
    material = loaded.visual.material
    assert material.baseColorTexture.size == (256, 256)
    colors = np.asarray(material.baseColorTexture)
    assert (colors[..., 3] == 255).all()
    covered = colors[mesh["mask"]][:, :3] / 255
    nearest = np.round(((mesh["positions"] + 0.5) * 512 - 0.5) / 73) * 73 / 511
    assert np.abs(covered - nearest).max() < 0.02
    surface = np.asarray(material.metallicRoughnessTexture)
    assert set(np.unique(surface[..., 1])) == {178} and set(np.unique(surface[..., 2])) == {76}


def test_unusable_materials_are_rejected(tmp_path, sphere_voxels, materials):
    mesh = prepare_mesh(*sphere_voxels, MeshOptions(16, 200, 64))
    coordinates, attributes = materials
    attributes[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        export_pbr(mesh, coordinates, attributes, tmp_path / "result.glb")
    assert not list(tmp_path.iterdir())


def test_glb_without_normals_is_rejected(tmp_path):
    header = json.dumps({"meshes": [{"primitives": [{"material": 0, "attributes": {}}]}],
                         "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
                         "textures": [{"source": 0}], "images": [{"uri": "outside.png"}]}).encode()
    path = tmp_path / "bad.glb"
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(header)) + struct.pack("<II", len(header), 0x4E4F534A) + header)
    with pytest.raises(ValueError, match="not embedded"):
        validate_glb(path)
    path.write_bytes(b"glTF")
    with pytest.raises(ValueError, match="header"):
        validate_glb(path)


def test_sampler_interpolates_between_voxels_and_falls_back_to_the_nearest():
    sampler = VoxelSampler([[0, 0, 0], [1, 0, 0]], [[0.0], [1.0]], grid_size=2)
    centers = np.array([[-0.25, -0.25, -0.25], [0.0, -0.25, -0.25], [0.25, -0.25, -0.25], [0.25, 0.49, 0.49]])
    np.testing.assert_allclose(sampler.sample(centers)[:, 0], [0, 0.5, 1, 1])


def test_uncovered_texels_take_the_nearest_covered_value():
    mask = np.zeros((4, 6), dtype=bool)
    mask[1, 1] = mask[2, 4] = True
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[1, 1], image[2, 4] = 10, 200
    filled, = fill_uncovered(mask, image)
    np.testing.assert_array_equal(filled[mask], image[mask])
    assert (filled[:, :2] == 10).all() and (filled[:, 4:] == 200).all()
