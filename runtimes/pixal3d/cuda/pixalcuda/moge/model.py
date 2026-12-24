# Copyright (c) Microsoft Corporation. MIT license, see licenses/MoGe-LICENSE.
"""The parts of MoGe-2 that lead to the focal length: encoder, neck, points and mask."""

import math

import numpy as np
from scipy.optimize import least_squares
import torch
from torch import nn
from torch.nn import functional as functional

from ..weights import load_model, read_checkpoint
from .dinov2 import CHANNELS, PATCH, DinoV2

WIDTHS = (1024, 256, 128, 64, 32)
TOKENS = 3600
FOCAL_GRID = 64
_LAYERS = (5, 11, 17, 23)
_STACK = {"dim_res_blocks": list(WIDTHS), "res_block_in_norm": "none", "res_block_hidden_norm": "none",
          "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]}
_HEAD = {"dim_in": list(WIDTHS), "num_res_blocks": [0, 1, 1, 1, 0], **_STACK}

# The configuration stored in the checkpoint that this code reproduces.
CONFIG = {
    "encoder": {"backbone": "dinov2_vitl14", "intermediate_layers": list(_LAYERS), "dim_out": 1024},
    "neck": {"dim_in": [1026, 2, 2, 2, 2], "dim_out": None, "num_res_blocks": [0, 2, 2, 2, 0], **_STACK},
    "points_head": {"dim_out": [None, None, None, None, 3], **_HEAD},
    "mask_head": {"dim_out": [None, None, None, None, 1], **_HEAD},
    "scale_head": {"dims": [1024, 1024, 1024, 1]},
    "remap_output": "exp",
    "num_tokens_range": [1200, TOKENS],
}
# The metric scale and the training mask do not change the focal length.
UNUSED_TENSORS = ("encoder.backbone.mask_token",
                  *(f"scale_head.{layer}.{name}" for layer in (0, 2, 4) for name in ("weight", "bias")))


def view_plane(rows, columns, aspect_ratio, device):
    """Return [2, rows, columns] pixel centers. The image corners are at distance one."""
    diagonal = math.sqrt(1 + aspect_ratio ** 2)
    span_x = aspect_ratio / diagonal * (columns - 1) / columns
    span_y = 1 / diagonal * (rows - 1) / rows
    horizontal = torch.linspace(-span_x, span_x, columns, device=device)
    vertical = torch.linspace(-span_y, span_y, rows, device=device)
    return torch.stack(torch.meshgrid(horizontal, vertical, indexing="xy"))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DinoV2()
        self.output_projections = nn.ModuleList([nn.Conv2d(CHANNELS, WIDTHS[0], 1) for _ in _LAYERS])
        self.register_buffer("image_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("image_std", torch.ones(1, 3, 1, 1))

    def forward(self, image, rows, columns):
        resized = functional.interpolate(image, (rows * PATCH, columns * PATCH), mode="bilinear", antialias=True)
        features = self.backbone((resized - self.image_mean) / self.image_std, _LAYERS)
        return torch.stack([
            projection(feature.transpose(1, 2).unflatten(2, (rows, columns)).contiguous())
            for projection, feature in zip(self.output_projections, features)
        ], 1).sum(1)


def convolution(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode="replicate")


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # The empty places are normalization layers that this checkpoint does not use.
        self.layers = nn.Sequential(nn.Identity(), nn.ReLU(), convolution(channels, channels),
                                    nn.Identity(), nn.ReLU(), convolution(channels, channels))

    def forward(self, features):
        return self.layers(features) + features


class ConvStack(nn.Module):
    """Five levels, each twice as wide and high as the one before."""

    def __init__(self, inputs, blocks, out_channels=None):
        super().__init__()
        self.input_blocks = nn.ModuleList([nn.Conv2d(source, width, 1) for source, width in zip(inputs, WIDTHS)])
        self.resamplers = nn.ModuleList()
        for level, (width, following) in enumerate(zip(WIDTHS, WIDTHS[1:])):
            last = level == len(WIDTHS) - 2
            self.resamplers.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear") if last else nn.ConvTranspose2d(width, following, 2, stride=2),
                convolution(width if last else following, following)))
        self.res_blocks = nn.ModuleList([
            nn.Sequential(*(Residual(width) for _ in range(count))) for width, count in zip(WIDTHS, blocks)])
        self.output_blocks = nn.ModuleList([nn.Identity() for _ in WIDTHS])
        if out_channels is not None:
            self.output_blocks[-1] = nn.Conv2d(WIDTHS[-1], out_channels, 1)

    def forward(self, inputs):
        outputs = []
        for level, source in enumerate(inputs):
            projected = self.input_blocks[level](source)
            features = projected if level == 0 else features + projected
            features = self.res_blocks[level](features)
            outputs.append(self.output_blocks[level](features))
            if level < len(self.resamplers):
                features = self.resamplers[level](features)
        return outputs


class MoGe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.neck = ConvStack(CONFIG["neck"]["dim_in"], CONFIG["neck"]["num_res_blocks"])
        self.points_head = ConvStack(WIDTHS, CONFIG["points_head"]["num_res_blocks"], 3)
        self.mask_head = ConvStack(WIDTHS, CONFIG["mask_head"]["num_res_blocks"], 1)

    def forward(self, image):
        """Return points [H, W, 3] up to a depth offset, and mask [H, W], of one RGB image [1, 3, H, W]."""
        height, width = image.shape[-2:]
        aspect_ratio = width / height
        rows, columns = round((TOKENS / aspect_ratio) ** 0.5), round((TOKENS * aspect_ratio) ** 0.5)
        levels = [view_plane(rows * 2 ** level, columns * 2 ** level, aspect_ratio, image.device)[None]
                  for level in range(len(WIDTHS))]
        levels[0] = torch.cat((self.encoder(image, rows, columns), levels[0]), 1)
        features = self.neck(levels)
        points, mask = (
            functional.interpolate(head(features)[-1], (height, width), mode="bilinear", align_corners=False)[0]
            for head in (self.points_head, self.mask_head))
        depth = points[2:].exp()
        return torch.cat((points[:2] * depth, depth)).permute(1, 2, 0), mask[0].sigmoid() > 0.5


def solve_focal(plane, points):
    """Solve min |focal * xy / (z + shift) - plane|. The focal length is relative to half the diagonal."""
    xy, z = points[:, :2], points[:, 2]

    def project(shift):
        projected = xy / (z + shift)[:, None]
        return projected, (projected * plane).sum() / np.square(projected).sum()

    def error(shift):
        projected, focal = project(shift)
        return (focal * projected - plane).ravel()

    shift = least_squares(error, x0=0, ftol=1e-3, method="lm").x.squeeze().astype(np.float32)
    return float(project(shift)[1])


def load_moge(path, device):
    checkpoint = read_checkpoint(path)
    if checkpoint.get("model_config") != CONFIG:
        raise ValueError("Unsupported MoGe checkpoint. The field of view needs MoGe-2 ViT-L without normals.")
    return load_model(MoGe, checkpoint["model"], device, torch.float32, UNUSED_TENSORS)


@torch.inference_mode()
def estimate_fov(model, image):
    """Return the horizontal field of view of an RGB image [1, 3, H, W] in degrees."""
    height, width = image.shape[-2:]
    points, mask = model(image)
    sample = lambda values: functional.interpolate(values[None], (FOCAL_GRID, FOCAL_GRID), mode="nearest")[0]
    mask = (sample(mask[None].float())[0] > 0).cpu().numpy()
    points = sample(points.permute(2, 0, 1)).permute(1, 2, 0).cpu().numpy()[mask]
    plane = sample(view_plane(height, width, width / height, image.device)).permute(1, 2, 0).cpu().numpy()[mask]
    focal = solve_focal(plane, points) if len(points) >= 2 else math.nan
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError("The camera estimate has no valid focal length. Set the field of view instead.")
    # From half the diagonal to the width of the image.
    aspect_ratio = width / height
    return math.degrees(2 * math.atan(aspect_ratio / math.sqrt(1 + aspect_ratio ** 2) / focal))
