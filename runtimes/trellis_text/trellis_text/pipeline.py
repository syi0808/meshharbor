"""The stages from a prompt to a mesh file, the same for both backends."""

import math

from . import checkpoints
from .progress import stage
from .tokenizer import token_ids


def generate(backend, weights, prompt):
    """Return the cells, cell features and grid size of the decoded mesh.

    The backend loads each model for its own stage and frees it afterwards, so that
    only one of them is in memory at a time.
    """
    missing = checkpoints.missing_files(weights)
    if missing:
        raise FileNotFoundError(f"Missing TRELLIS Text files: {', '.join(missing)}")
    settings = checkpoints.pipeline_settings(weights)

    stage("text_conditioning")
    positive, negative = backend.encode_text(token_ids(weights / "clip", prompt))
    stage("generate_structure")
    cells = backend.sample_structure(positive, negative, settings["sparse_structure_sampler"])
    if not len(cells):
        raise RuntimeError("TRELLIS produced no occupied cells; try another seed or prompt.")
    stage("generate_latents")
    latents = backend.sample_latents(
        cells, positive, negative, settings["slat_sampler"], settings["slat_normalization"])
    stage("generate_mesh")
    return backend.decode_mesh(cells, latents)


def export_mesh(cells, features, resolution, target_faces, output):
    import trimesh

    from .flexicubes_tables import check_table, dmc_table
    from .surface import extract_surface

    vertices, faces = extract_surface(cells, features, resolution, (dmc_table, check_table))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    # TRELLIS is Z-up and GLB is Y-up.
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, (1, 0, 0)))
    if len(mesh.faces) > target_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
    mesh.export(str(output))
