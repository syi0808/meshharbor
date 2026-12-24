"""The mesh steps that run in a second process while the GPU is busy."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import psutil
import pytest

from pixalcuda.mesh import decoder_output_to_mesh
from pixalcuda.mesh_worker import MeshOptions, MeshTask, prepare_mesh

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = MeshOptions(resolution=16, target_faces=200, texture_size=64)


def test_second_process_returns_the_same_mesh(sphere_voxels):
    expected = prepare_mesh(*sphere_voxels, OPTIONS)
    with MeshTask(*sphere_voxels, OPTIONS) as task:
        actual = task.result()
    for name in ("vertices", "faces", "normals", "uvs", "mask", "positions"):
        assert actual[name].dtype == expected[name].dtype
        np.testing.assert_array_equal(actual[name], expected[name])
    assert actual["cleanup"] == expected["cleanup"]
    assert actual["cleanup"]["before"]["triangles"] > 200 and len(actual["faces"]) <= 220
    assert list(actual["elapsed_seconds"]) == ["mesh_extract", "mesh_cleanup", "uv_unwrap", "uv_rasterize"]
    assert actual["peak_rss_bytes"] > 10_000_000
    assert not task.process.is_alive()


def test_covered_texels_lie_on_the_surface(sphere_voxels):
    mesh = prepare_mesh(*sphere_voxels, MeshOptions(16, 100000, 128))
    assert len(mesh["positions"]) == mesh["mask"].sum() > 1000
    assert mesh["cleanup"]["before"]["boundary_edges"] == 0
    # The upper corner of voxel 8 is the center of the sphere.
    radius = np.linalg.norm(mesh["positions"] - 1 / 16, axis=1)
    assert np.abs(radius - 6 / 16).max() < 1 / 16


def test_a_failure_arrives_with_its_traceback(sphere_voxels):
    attributes, coordinates = sphere_voxels
    attributes[:, 3:6] = -1
    with MeshTask(attributes, coordinates, OPTIONS) as task:
        with pytest.raises(RuntimeError, match="(?s)Traceback.*The decoded shape has no surface"):
            task.result()


def test_no_process_is_left_behind(sphere_voxels):
    with pytest.raises(KeyboardInterrupt):
        with MeshTask(*sphere_voxels, OPTIONS) as task:
            raise KeyboardInterrupt
    assert not task.process.is_alive()
    with MeshTask(*sphere_voxels, OPTIONS) as task:
        task.process.kill()
        with pytest.raises(RuntimeError, match="exit code -9"):
            task.result()


def test_the_process_ends_when_its_parent_is_killed(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(f"""
import sys, time
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
from pixalcuda.mesh_worker import MeshTask

class Slow:
    @property
    def resolution(self):
        print("working", flush=True)
        time.sleep(60)

if __name__ == "__main__":
    task = MeshTask(np.zeros((1, 7)), np.zeros((1, 4)), Slow())
    print(task.process.pid, flush=True)
    time.sleep(60)
""")
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    try:
        child = psutil.Process(int(parent.stdout.readline()))
        assert parent.stdout.readline() == "working\n"
        parent.kill()
        parent.wait()
        child.wait(timeout=20)
    finally:
        parent.kill()
        parent.stdout.close()


def test_mesh_process_does_not_load_torch():
    code = ("import sys, worker, pixalcuda.mesh_worker, pixalcuda.mesh, pixalcuda.topology, pixalcuda.uv; "
            "sys.exit('torch' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False).returncode == 0


def test_extraction_ignores_voxel_order_and_drops_incomplete_quads(sphere_voxels):
    attributes, coordinates = sphere_voxels
    vertices, faces = decoder_output_to_mesh(attributes, coordinates, 16)
    assert vertices.dtype == np.float32 and len(vertices) == len(coordinates)
    order = np.random.default_rng(0).permutation(len(coordinates))
    shuffled = decoder_output_to_mesh(attributes[order], coordinates[order], 16)

    def triangles(vertices, faces):
        return np.unique(vertices[faces].reshape(len(faces), -1), axis=0)

    np.testing.assert_array_equal(triangles(vertices, faces), triangles(*shuffled))
    fewer = decoder_output_to_mesh(attributes[1:], coordinates[1:], 16)[1]
    assert 0 < len(fewer) < len(faces)


def test_quads_are_split_along_the_heavier_diagonal():
    coordinates = np.array([[0, 1, y, z] for y in (0, 1) for z in (0, 1)])
    attributes = np.zeros((4, 7), dtype=np.float32)
    attributes[0, 3] = 1  # Only the first voxel's edge along x is crossed. Its quad is 0, 1, 3, 2.
    attributes[[0, 3], 6] = 5
    assert decoder_output_to_mesh(attributes, coordinates, 16)[1].tolist() == [[0, 1, 3], [0, 3, 2]]
    attributes[[1, 2], 6] = 9
    assert decoder_output_to_mesh(attributes, coordinates, 16)[1].tolist() == [[0, 1, 2], [2, 1, 3]]
