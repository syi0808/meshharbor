"""MoGe-2 (ViT-L), reduced to estimating the field of view of one image.

From microsoft/MoGe at b942f00bdc2a2a23ebb474fbe034d487e6dcceec. dinov2.py keeps
Meta's Apache-2.0 notice; the rest is MIT. See licenses/MoGe-LICENSE.
"""

from .model import estimate_fov, load_moge

__all__ = ["estimate_fov", "load_moge"]
