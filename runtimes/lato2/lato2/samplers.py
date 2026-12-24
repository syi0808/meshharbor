"""LATO.2's and TRELLIS's Euler samplers. Each step reports progress.

Adapted from LoHhhha/LATO.2 (MIT) and microsoft/TRELLIS (Copyright (c) Microsoft Corporation, MIT).
"""

import numpy as np
import torch

from .progress import progress


def sample_guided(velocity, noise, cond, *, steps, strength, rescale_t, interval=(0.0, 1.0)):
    """Integrate `velocity(x, 1000 * t, cond)` from noise at t = 1 to a sample at t = 0.

    Guidance compares the prediction with one for an all-zero condition.
    """
    times = np.linspace(1, 0, steps + 1)
    times = (rescale_t * times / (1 + (rescale_t - 1) * times)).tolist()
    x, uncond = noise, torch.zeros_like(cond)
    progress(0, steps)
    for done, (t, following) in enumerate(zip(times, times[1:]), 1):
        prediction = velocity(x, 1000 * t, cond)
        if interval[0] <= t <= interval[1]:
            prediction = (1 + strength) * prediction - strength * velocity(x, 1000 * t, uncond)
        x = x - (t - following) * prediction
        progress(done, steps)
    return x


def sample_forward(velocity, noise, *, steps):
    """Integrate `velocity(x, t)` from noise at t = 0 to a sample at t = 1."""
    times = np.linspace(0, 1, steps + 1).tolist()
    x = noise
    progress(0, steps)
    for done, (t, following) in enumerate(zip(times, times[1:]), 1):
        x = x + (following - t) * velocity(x, t)
        progress(done, steps)
    return x
