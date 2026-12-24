import pytest
import torch
from torch.nn import functional as functional

from pixalcuda.flow import Flow, ProjectAttention, cfg_rescale, sample_flow
from pixalcuda.limits import Limits
from pixalcuda.ops import apply_rope, attention, rope_phases


@pytest.mark.parametrize("chunk", [1, 7, 100])
def test_query_chunking_preserves_global_attention(chunk):
    generator = torch.Generator().manual_seed(42)
    queries = torch.randn(1, 3, 23, 12, generator=generator)
    keys = torch.randn(1, 3, 29, 12, generator=generator)
    values = torch.randn(1, 3, 29, 12, generator=generator)
    expected = functional.scaled_dot_product_attention(queries, keys, values)
    torch.testing.assert_close(attention(queries, keys, values, chunk), expected)


def test_rope_matches_complex_rotation():
    coordinates = torch.tensor([[0, 1, 2], [4, 8, 3]])
    features = torch.randn(2, 3, 128)
    cosine, sine = rope_phases(coordinates, 128)
    complex_features = torch.view_as_complex(features.reshape(2, 3, 64, 2))
    expected = torch.view_as_real(complex_features * torch.complex(cosine, sine)).flatten(-2)
    torch.testing.assert_close(apply_rope(features, (cosine, sine)), expected)


def test_constant_negative_context_matches_explicit_zero_conditioning():
    module = ProjectAttention(24, 3, 16, 8, Limits())
    features = torch.randn(13, 24)
    context = {"global": torch.zeros(1, 5, 16), "proj": torch.zeros(1, 13, 8)}
    with torch.inference_mode():
        expected = module(features, context)
        actual = module.unconditional().expand_as(expected)
    torch.testing.assert_close(actual, expected)


def test_cfg_rescale_uses_population_std_for_sparse():
    positive = torch.tensor([[1., 2.], [3., 4.]])
    guided = positive * 3
    torch.testing.assert_close(cfg_rescale(positive, guided, True), positive)
    assert torch.isfinite(cfg_rescale(positive, torch.zeros_like(positive), True)).all()


def test_limits_reject_nonpositive_values():
    with pytest.raises(ValueError):
        Limits(attention_queries=0)


@pytest.fixture
def tiny_sampling():
    """A flow model with random weights, and the inputs of sample_flow."""
    torch.manual_seed(12)
    model = Flow(8, 8, 16, channels=48, heads=4, blocks=2, hidden=96, context_channels=16, dense=True)
    coordinates = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(2))
    context = {"global": torch.randn(1, 5, 16), "proj": torch.randn(1, 8, 16)}
    return model, torch.randn(1, 8, 2, 2, 2), context, coordinates


def test_cached_and_uncached_sampling_match(tiny_sampling):
    params = {"steps": 3, "guidance_strength": 7.5, "guidance_interval": (0, 1)}
    expected = sample_flow(*tiny_sampling, params)
    tiny_sampling[0].limits = Limits(conditioning_cache_mb=0)
    torch.testing.assert_close(sample_flow(*tiny_sampling, params), expected)


def test_every_step_reports_progress(tiny_sampling, capsys):
    sample_flow(*tiny_sampling, {"steps": 3})
    assert capsys.readouterr().out.splitlines() == [f"=== progress {step}/3 ===" for step in (1, 2, 3)]


class ScriptedFlow(Flow):
    """Answers with a function of the sample and the time, and records which passes ran."""

    def __init__(self):
        super().__init__(4, 4, 4, channels=24, heads=2, blocks=0, hidden=8, context_channels=4)
        self.passes = []

    def forward(self, sample, timestep, *_inputs, negative=False, concat=None):
        time = float(timestep) / 1000
        self.passes.append((round(time, 3), negative))
        return sample.sin() * (0.3 if negative else 0.8) + time


@pytest.mark.parametrize("reuse,negatives", [(1, 4), (2, 2), (3, 2), (100, 1)])
def test_guidance_reuse_skips_unconditional_passes(reuse, negatives):
    model = ScriptedFlow()
    noise = torch.randn((6, 4), generator=torch.Generator().manual_seed(3))
    params = {"steps": 5, "guidance_strength": 4.0, "guidance_rescale": 0.0, "guidance_interval": (0.3, 1.0), "rescale_t": 1.0}
    context = {"global": torch.zeros(1, 5, 4), "proj": torch.zeros(1, 6, 4)}
    actual = sample_flow(model, noise, context, torch.zeros((6, 3)), params, guidance_reuse=reuse)
    assert sum(not negative for _, negative in model.passes) == 5
    assert sum(negative for _, negative in model.passes) == negatives

    expected, direction = noise, None
    for step in range(5):
        time = 1 - step / 5
        positive = expected.sin() * 0.8 + time
        if time >= 0.3:
            if step % reuse == 0:
                direction = positive - (expected.sin() * 0.3 + time)
            positive = positive + 3 * direction
        expected = expected - positive / 5
    torch.testing.assert_close(actual, expected)


def test_guidance_reuse_of_one_changes_no_bit(tiny_sampling):
    params = {"steps": 4, "guidance_strength": 7.5, "guidance_interval": (0, 1)}
    expected = sample_flow(*tiny_sampling, params)
    assert torch.equal(sample_flow(*tiny_sampling, params, guidance_reuse=1), expected)
    assert not torch.equal(sample_flow(*tiny_sampling, params, guidance_reuse=2), expected)
    with pytest.raises(ValueError, match="reuse"):
        sample_flow(*tiny_sampling, params, guidance_reuse=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA GPU required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_attention_matches_fp32_reference(dtype):
    queries = torch.randn(1, 12, 513, 128, device="cuda", dtype=dtype)
    with torch.inference_mode():
        actual = attention(queries, queries, queries, 128)
        expected = functional.scaled_dot_product_attention(queries.float(), queries.float(), queries.float())
    torch.testing.assert_close(actual.float(), expected, atol=0.01, rtol=0.01)
