"""Reusing the guidance direction: fewer model passes, and off by default."""

import mlx.core as mx
import numpy as np
import pytest

from pixalmlx.samplers import flow_euler_sample

POSITIVE, NEGATIVE = mx.ones((1, 1)), mx.zeros((1, 1))


class CountingModel:
    """A model whose guidance direction does not depend on the sample."""

    def __init__(self):
        self.passes = []

    def __call__(self, sample, timestep, conditioning, **_options):
        positive = bool(conditioning.item())
        self.passes.append("positive" if positive else "negative")
        return 0.1 * sample + (0.5 if positive else 0.2)


def sample(model, **options):
    noise = mx.random.normal((1, 4, 3, 3, 3), key=mx.random.key(3))
    return np.array(flow_euler_sample(model, noise, POSITIVE, NEGATIVE, steps=8, guidance_strength=4.0,
                                      guidance_interval=(0.5, 1.0), rescale_t=1.0, **options))


@pytest.mark.parametrize("rescale", [0.0, 0.7])
def test_reuse_skips_passes_and_is_exact_for_a_constant_direction(rescale):
    every, second = CountingModel(), CountingModel()
    expected = sample(every, guidance_rescale=rescale)
    actual = sample(second, guidance_rescale=rescale, guidance_reuse=2)
    # Steps start at 1, 7/8, ... so five of the eight are inside the interval.
    assert every.passes.count("positive") == second.passes.count("positive") == 8
    assert every.passes.count("negative") == 5 and second.passes.count("negative") == 3
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_without_reuse_the_sampler_is_unchanged():
    assert np.array_equal(sample(CountingModel()), sample(CountingModel(), guidance_reuse=1))
    with pytest.raises(ValueError, match="guidance reuse must be positive"):
        sample(CountingModel(), guidance_reuse=0)


def test_progress_counts_every_step():
    seen = []
    sample(CountingModel(), guidance_reuse=3, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(step, 8) for step in range(1, 9)]
