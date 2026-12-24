"""Prepares the conditioning image: one object on black, cropped as LATO.2 was trained.

`crop_foreground` is adapted from LoHhhha/LATO.2 (MIT).
"""

import numpy as np
from PIL import Image

LONGEST_SIDE = 1024


def load(path):
    image = Image.open(path)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    image = image.convert("RGBA" if has_alpha else "RGB")
    scale = min(1.0, LONGEST_SIDE / max(image.size))
    if scale < 1:
        size = [max(1, int(side * scale)) for side in image.size]
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def is_cut_out(image):
    """Whether the image already says which pixels belong to the object."""
    return image.mode == "RGBA" and image.getchannel("A").getextrema()[0] < 255


def crop_foreground(rgba, size, padding=1.2):
    """Crop a square around the object and put it on black. (size, size, 3) uint8"""
    ys, xs = np.nonzero(np.asarray(rgba)[:, :, 3] > 0.8 * 255)
    if not len(xs):
        raise ValueError("No object was found in the image.")
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    half = int(max(x1 - x0, y1 - y0) * padding) // 2
    if half < 1:
        raise ValueError("The object in the image is too small.")
    crop = rgba.crop((center_x - half, center_y - half, center_x + half, center_y + half))
    pixels = np.asarray(crop.resize((size, size), Image.Resampling.LANCZOS)).astype(np.float32) / 255
    return (pixels[:, :, :3] * pixels[:, :, 3:] * 255).astype(np.uint8)
