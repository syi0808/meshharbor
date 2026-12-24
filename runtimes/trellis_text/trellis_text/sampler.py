"""TRELLIS's Euler flow sampler with classifier-free guidance inside an interval.

It only uses array arithmetic, so both backends share it.
"""

import numpy as np

from .progress import progress


def timesteps(steps, rescale_t):
    times = np.linspace(1, 0, steps + 1)
    return [float(t) for t in rescale_t * times / (1 + (rescale_t - 1) * times)]


def sample(velocity, noise, positive, negative, spec, settle=lambda x: x):
    """Integrate `velocity(x, 1000 * t, cond)` from noise to a sample.

    `settle` runs after every step. MLX is lazy and has to evaluate the step there.
    """
    if spec["name"] != "FlowEulerGuidanceIntervalSampler":
        raise ValueError(f"Unexpected TRELLIS text sampler: {spec['name']}.")
    params = spec["params"]
    strength = params["cfg_strength"]
    first, last = params["cfg_interval"]
    times = timesteps(params["steps"], params["rescale_t"])
    x = noise
    progress(0, params["steps"])
    for done, (t, following) in enumerate(zip(times, times[1:]), 1):
        prediction = velocity(x, 1000 * t, positive)
        if first <= t <= last:
            unguided = velocity(x, 1000 * t, negative)
            prediction = (1 + strength) * prediction - strength * unguided
        x = settle(x - (t - following) * prediction)
        progress(done, params["steps"])
    return x
