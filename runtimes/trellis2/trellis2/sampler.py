"""Euler sampler for flow models with classifier-free guidance."""

import numpy as np


def sample(predict, noise, steps, rescale_t, guidance_strength, guidance_rescale=0.0,
           guidance_interval=(0.0, 1.0), sigma_min=1e-5, on_step=lambda: None):
    """Follow the flow from noise to a latent.

    `predict(x, t, conditioned)` returns the flow at time `t`, which runs from 1
    to 0, with or without the image.
    """
    times = np.linspace(1, 0, steps + 1)
    times = (rescale_t * times / (1 + (rescale_t - 1) * times)).tolist()
    x = noise
    for t, after in zip(times, times[1:]):
        flow = predict(x, t, True)
        if guidance_strength != 1 and guidance_interval[0] <= t <= guidance_interval[1]:
            guided = guidance_strength * flow + (1 - guidance_strength) * predict(x, t, False)
            if guidance_rescale > 0:
                # Strong guidance widens the range of the latent. Bring some of it back.
                sigma = sigma_min + (1 - sigma_min) * t
                plain = (1 - sigma_min) * x - sigma * flow
                strong = (1 - sigma_min) * x - sigma * guided
                ratio = plain.std() / strong.std()
                latent = guidance_rescale * strong * ratio + (1 - guidance_rescale) * strong
                guided = ((1 - sigma_min) * x - latent) / sigma
            flow = guided
        x = x - (t - after) * flow
        on_step()
    return x
