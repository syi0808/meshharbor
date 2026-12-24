"""Failures that belong to one sample. Another seed can avoid them."""

import torch


class Rejected(Exception):
    """This seed gave no usable mesh."""


def check_finite(stage, value):
    """Stop if a stage left the half-precision range that Metal and autocast work in."""
    if not torch.isfinite(value).all():
        raise Rejected(
            f"LATO.2 {stage} produced NaN or infinite values. "
            "A value probably exceeded the half-precision range.")
    return value
