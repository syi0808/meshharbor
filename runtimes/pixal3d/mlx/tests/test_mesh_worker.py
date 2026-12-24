"""The mesh steps that run in a second process while the GPU is busy."""

import subprocess
import sys

import numpy as np
import pytest

from pixalmlx import mesh_worker
from pixalmlx.mesh_extract import decoder_output_to_mesh
from pixalmlx.mesh_worker import MeshOptions, MeshTask, prepare_mesh


def sphere_voxels(size=16, radius=6.0):
    """Decoder output for a sphere: a voxel owns the edges that leave its lower corner."""
    grid = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = np.linalg.norm(grid - size / 2, axis=1).reshape(size, size, size) < radius
    crossings = np.stack([inside != np.roll(inside, -1, axis=axis) for axis in range(3)], axis=-1)
    active = np.zeros((size, size, size), dtype=bool)
    for axis in range(3):
        for a in (0, 1):
            for b in (0, 1):
                shift = [a, b]
                shift.insert(axis, 0)
                active |= np.roll(crossings[..., axis], shift, axis=(0, 1, 2))
    coords = np.argwhere(active)
    features = np.zeros((len(coords), 7), dtype=np.float32)
    features[:, 3:6] = np.where(crossings[tuple(coords.T)], 1.0, -1.0)
    return features, np.column_stack([np.zeros(len(coords), dtype=np.int32), coords])


OPTIONS = MeshOptions(resolution=16, target_faces=200)


def test_second_process_returns_the_same_mesh():
    voxels = sphere_voxels()
    expected = prepare_mesh(*voxels, OPTIONS)
    with MeshTask(*voxels, OPTIONS) as task:
        actual = task.result()
    for name in ("vertices", "faces", "uvs"):
        np.testing.assert_array_equal(actual[name], expected[name])
    assert actual["raw_faces"] > 200 and len(actual["faces"]) <= 220
    assert set(actual["timings"]) == {"mesh_extract_ms", "mesh_cleanup_ms", "uv_unwrap_ms"}
    assert not task.process.is_alive()


def test_failures_and_early_exits_do_not_leave_a_process():
    features, coords = sphere_voxels()
    features[:, 3:6] = -1
    with MeshTask(features, coords, OPTIONS) as task:
        with pytest.raises(RuntimeError, match="The decoded shape has no surface"):
            task.result()
    with pytest.raises(KeyboardInterrupt):
        with MeshTask(*sphere_voxels(), OPTIONS) as task:
            raise KeyboardInterrupt
    assert not task.process.is_alive()
    with MeshTask(*sphere_voxels(), OPTIONS) as task:
        task.process.kill()
        with pytest.raises(RuntimeError, match="exit code -9"):
            task.result()


def test_mesh_process_does_not_load_mlx():
    code = "import sys, pixalmlx.mesh_worker, pixalmlx.mesh_extract, pixalmlx.uv, pixalmlx.mesh_budget, worker; " \
           "sys.exit('mlx' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_parts_are_filtered_before_edges_are_split(monkeypatch):
    calls = []
    for name in ("remove_duplicate_faces", "remove_small_components", "keep_largest_component", "cleanup_mesh",
                 "orient_faces_by_adjacency"):
        monkeypatch.setattr(mesh_worker.mesh_cleanup, name,
                            lambda v, f, _name=name, **options: (calls.append((_name, options)), (v, f))[1])
    monkeypatch.setattr(mesh_worker, "simplify", lambda v, f, target: (calls.append(("simplify", target)), (v, f))[1])
    mesh_worker.clean_and_simplify("v", "f", OPTIONS)
    assert [name for name, _ in calls] == ["remove_duplicate_faces", "remove_small_components", "simplify",
                                           "cleanup_mesh", "orient_faces_by_adjacency"]
    assert calls[3][1] == {"min_component_area": 0, "do_fix_normals": False}
    calls.clear()
    mesh_worker.clean_and_simplify("v", "f", MeshOptions(16, 200, keep_largest=True))
    assert calls[1][0] == "keep_largest_component"
    calls.clear()
    mesh_worker.clean_and_simplify("v", "f", MeshOptions(16, 200, no_cleanup=True))
    assert calls == [("simplify", 200)]


def test_extraction_ignores_voxel_order_and_drops_incomplete_quads():
    features, coords = sphere_voxels()
    vertices, faces = decoder_output_to_mesh(features, coords, resolution=16)
    corners = vertices[faces]
    order = np.random.default_rng(0).permutation(len(coords))
    shuffled_vertices, shuffled_faces = decoder_output_to_mesh(features[order], coords[order], resolution=16)
    key = lambda triangles: np.unique(triangles.reshape(len(triangles), -1), axis=0)
    np.testing.assert_array_equal(key(corners), key(shuffled_vertices[shuffled_faces]))
    fewer = decoder_output_to_mesh(features[1:], coords[1:], resolution=16)[1]
    assert 0 < len(fewer) < len(faces)
