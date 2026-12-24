"""Mesh extraction, cleanup, simplification and UV unwrapping, in a second process.

These steps use the CPU only and need nothing from the texture model, so they run
while the GPU samples and decodes the texture. This module must not import torch.
"""

from dataclasses import dataclass
import multiprocessing
import os
import resource
import sys
import threading
import time
import traceback

import numpy as np


@dataclass(frozen=True)
class MeshOptions:
    resolution: int
    target_faces: int
    texture_size: int


def prepare_mesh(attributes, coordinates, options):
    """Turn the shape decoder's voxels into an unwrapped mesh and its covered texels."""
    from .mesh import decoder_output_to_mesh
    from .topology import clean_geometry, shading_geometry
    from .uv import rasterize_uv, uv_unwrap

    marks = [time.perf_counter()]
    vertices, faces = decoder_output_to_mesh(attributes, coordinates, options.resolution)
    marks.append(time.perf_counter())
    vertices, faces, cleanup = clean_geometry(vertices, faces, options.target_faces)
    marks.append(time.perf_counter())
    vertices, faces, normals = shading_geometry(vertices, faces)
    if not np.isfinite(normals).all() or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5):
        raise ValueError("Clean geometry must produce finite unit vertex normals before UV splitting")
    faces, uvs, mapping = uv_unwrap(vertices, faces)
    vertices, normals = vertices[mapping], normals[mapping]
    marks.append(time.perf_counter())
    owners, weights = rasterize_uv(uvs, faces, options.texture_size)
    mask = owners >= 0
    if not mask.any():
        raise ValueError("UV atlas has no covered texels")
    positions = (vertices[faces[owners[mask]]] * weights[mask][..., None]).sum(1)
    marks.append(time.perf_counter())
    names = ("mesh_extract", "mesh_cleanup", "uv_unwrap", "uv_rasterize")
    # Linux counts kilobytes here, macOS bytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"vertices": vertices, "faces": faces, "normals": normals, "uvs": uvs,
            "mask": mask, "positions": positions, "cleanup": cleanup, "peak_rss_bytes": peak,
            "elapsed_seconds": {name: end - start for name, start, end in zip(names, marks, marks[1:])}}


def _stop_with_parent():
    multiprocessing.parent_process().join()
    os._exit(1)


def _run(sender, attributes, coordinates, options):
    # A killed parent cannot stop this process, so do not outlive it.
    threading.Thread(target=_stop_with_parent, daemon=True).start()
    try:
        sender.send(("mesh", prepare_mesh(attributes, coordinates, options)))
    except BrokenPipeError:
        pass  # The parent has stopped.
    except Exception:
        sender.send(("error", traceback.format_exc()))
    finally:
        sender.close()


class MeshTask:
    """One mesh being prepared while the caller goes on. Use as a context manager."""

    def __init__(self, attributes, coordinates, options):
        # A forked child would inherit a CUDA context that it cannot use.
        context = multiprocessing.get_context("spawn")
        self.receiver, sender = context.Pipe(duplex=False)
        self.process = context.Process(
            target=_run, args=(sender, np.asarray(attributes), np.asarray(coordinates), options), daemon=True)
        self.process.start()
        # Only the child may hold the sending end: its death then ends result().
        sender.close()

    def result(self):
        try:
            kind, value = self.receiver.recv()
        except EOFError:
            self.process.join()
            raise RuntimeError(f"The mesh process stopped with exit code {self.process.exitcode}") from None
        if kind == "error":
            raise RuntimeError(f"Mesh preparation failed:\n{value}")
        return value

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.receiver.close()
        if self.process.is_alive():
            self.process.terminate()
        self.process.join()
