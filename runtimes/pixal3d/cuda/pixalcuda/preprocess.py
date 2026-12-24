"""Foreground framing of a single image, and the camera that it is projected with."""

import math

import numpy as np
from PIL import Image, ImageOps


def prepare_image(path):
    """Center the foreground on a black square with a margin of ten percent."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    foreground = np.argwhere(np.asarray(image)[..., 3] > 127)
    if not len(foreground):
        raise ValueError("Input has no foreground pixels")
    top, left = foreground.min(0)
    bottom, right = foreground.max(0) + 1
    side = max(2, int(math.ceil(max(bottom - top, right - left) * 1.1)))
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    box = (round(center_x - side / 2), round(center_y - side / 2), round(center_x - side / 2) + side, round(center_y - side / 2) + side)
    crop = image.crop(box)
    canvas = Image.new("RGB", crop.size, "black")
    canvas.paste(crop, mask=crop.getchannel("A"))
    return canvas


def camera_from_fov(fov_degrees):
    """Place the camera so that the object's cube fills the image."""
    if not 1 <= fov_degrees <= 150:
        raise ValueError("Horizontal FOV must be between 1 and 150 degrees")
    radians = math.radians(fov_degrees)
    return {"camera_angle_x": radians, "distance": 0.5 / math.tan(radians / 2), "mesh_scale": 1.0}
