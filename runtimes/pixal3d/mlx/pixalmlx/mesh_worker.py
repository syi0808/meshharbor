"""Mesh extraction, cleanup, simplification and UV unwrapping, in a second process.

These steps use the CPU only and need nothing from the texture model, so they run
while the GPU samples the texture. This module must not import MLX.
"""

from dataclasses import dataclass
import multiprocessing
import time
import traceback

import numpy as np

from . import mesh_cleanup


@dataclass(frozen=True)
class MeshOptions:
    resolution: int
    target_faces: int
    max_faces: int = 0
    no_cleanup: bool = False
    keep_largest: bool = False


def simplify(vertices, faces, target_faces):
    """Collapse edges in two steps: to three times the target, then to the target."""
    import fast_simplification

    if not target_faces or len(faces) <= target_faces:
        return vertices, faces
    if len(faces) > target_faces * 3:
        vertices, faces = fast_simplification.simplify(
            vertices, faces, target_reduction=1.0 - target_faces * 3 / len(faces))
    for _ in range(3):
        if len(faces) <= target_faces:
            break
        vertices, faces = fast_simplification.simplify(
            vertices, faces, target_reduction=1.0 - target_faces / len(faces))
        if len(faces) <= target_faces * 1.1:
            break
    return vertices, faces


def clean_and_simplify(vertices, faces, options):
    if not options.no_cleanup:
        vertices, faces = mesh_cleanup.remove_duplicate_faces(vertices, faces, verbose=False)
        # Drop loose parts before edges are split. Attached detail would
        # otherwise become many tiny parts and be deleted.
        keep = mesh_cleanup.keep_largest_component if options.keep_largest else mesh_cleanup.remove_small_components
        vertices, faces = keep(vertices, faces)
    vertices, faces = simplify(vertices, faces, options.target_faces)
    if not options.no_cleanup:
        vertices, faces = mesh_cleanup.cleanup_mesh(vertices, faces, min_component_area=0, do_fix_normals=False)
        # Follow shared edges only. Never turn a surface over by its signed volume.
        vertices, faces = mesh_cleanup.orient_faces_by_adjacency(vertices, faces, verbose=False)
    if options.max_faces:
        from .mesh_budget import enforce_face_limit

        vertices, faces = enforce_face_limit(vertices, faces, options.max_faces)
    return vertices, faces


def prepare_mesh(features, coords, options):
    """Turn the shape decoder's voxels into a UV-unwrapped mesh, with timings."""
    from .mesh_extract import decoder_output_to_mesh
    from .uv import uv_unwrap

    marks = [time.perf_counter()]
    vertices, faces = decoder_output_to_mesh(features, coords, resolution=options.resolution)
    if not len(faces):
        raise ValueError("The decoded shape has no surface")
    raw = len(faces)
    marks.append(time.perf_counter())
    vertices, faces = clean_and_simplify(vertices, faces, options)
    marks.append(time.perf_counter())
    vertices, faces, uvs, _ = uv_unwrap(vertices, faces)
    if options.max_faces and len(faces) > options.max_faces:
        raise RuntimeError("UV output exceeds the strict triangle budget")
    marks.append(time.perf_counter())
    names = ("mesh_extract_ms", "mesh_cleanup_ms", "uv_unwrap_ms")
    timings = {name: round((end - start) * 1000)
               for name, start, end in zip(names, marks, marks[1:], strict=False)}
    return {"vertices": vertices, "faces": faces, "uvs": uvs, "raw_faces": raw, "timings": timings}


def _run(sender, features, coords, options):
    try:
        sender.send(("mesh", prepare_mesh(features, coords, options)))
    except BrokenPipeError:
        pass  # The parent has stopped.
    except Exception:
        sender.send(("error", traceback.format_exc()))
    finally:
        sender.close()


class MeshTask:
    """One mesh being prepared while the caller goes on. Use as a context manager."""

    def __init__(self, features, coords, options):
        # A forked child would inherit Metal state that it cannot use.
        context = multiprocessing.get_context("spawn")
        self.receiver, sender = context.Pipe(duplex=False)
        self.process = context.Process(
            target=_run, args=(sender, np.asarray(features), np.asarray(coords), options), daemon=True)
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
