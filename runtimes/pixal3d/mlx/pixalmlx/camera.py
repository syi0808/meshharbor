"""The camera that the input image is projected with."""

import math

import numpy as np

from .cleanup import cleanup

DEFAULT_FOV = 0.8575560450553894  # Radians, about 49.1 degrees.


def camera_params(fov, mesh_scale=1.0):
    """Place a camera so that a grid corner projects onto the image corner."""
    # Blender axes: rotate the grid corner (-1, 0, 0) before scaling it.
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    corner = np.array([-1.0, 0.0, 0.0]) @ rotation.T / mesh_scale / 2.0
    resolution = 512
    focal = 16.0 / math.tan(fov / 2.0) * resolution / 32.0
    distance = focal * corner[0] / (-resolution / 2.0) - corner[1]
    return {"camera_angle_x": fov, "distance": float(distance), "mesh_scale": mesh_scale}


def estimate_fov(image, checkpoint):
    """Return the horizontal field of view that MoGe-2 estimates for an RGB image."""
    import mlx.core as mx
    from moge_mlx import MoGeModel, load_moge_weights

    from .torch_checkpoint import load_state_dict

    model = MoGeModel()
    load_moge_weights(model, load_state_dict(checkpoint), verbose=False)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    focal = float(np.array(model.infer(mx.array(pixels.transpose(2, 0, 1)))["intrinsics"])[0, 0])
    del model
    cleanup()
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError("The camera estimate has no valid focal length. Set the field of view instead.")
    return 2 * math.atan(1 / (2 * focal))
