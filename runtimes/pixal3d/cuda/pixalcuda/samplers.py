"""Sampler settings that a request changes. This module must not import torch."""

import math

STAGES = ("sparse_structure_sampler", "shape_slat_sampler", "tex_slat_sampler")
SETTINGS = ("steps", "guidance_strength", "guidance_rescale", "guidance_start", "guidance_end", "rescale_t")


def check_overrides(overrides):
    """Reject anything that the samplers would otherwise ignore."""
    if not isinstance(overrides, dict) or not all(isinstance(settings, dict) for settings in overrides.values()):
        raise ValueError("Sampler settings must be a JSON object with one object per sampler")
    for stage, settings in overrides.items():
        if stage not in STAGES:
            raise ValueError(f"Unknown sampler: {stage}")
        for name, value in settings.items():
            if name not in SETTINGS:
                raise ValueError(f"Unknown sampler setting: {stage}.{name}")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Sampler setting must be a finite number: {stage}.{name}")
        steps = settings.get("steps", 1)
        if not isinstance(steps, int) or steps < 1:
            raise ValueError(f"Sampling steps must be a positive integer: {stage}")
    return overrides


def tuned_params(defaults, settings):
    """Apply the settings of one sampler to the defaults of the model."""
    params = dict(defaults)
    interval = list(params.get("guidance_interval", (0.6, 1.0)))
    for name, value in settings.items():
        if name == "guidance_start":
            interval[0] = value
        elif name == "guidance_end":
            interval[1] = value
        else:
            params[name] = value
    params["guidance_interval"] = tuple(interval)
    return params
