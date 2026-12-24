import io
import unittest
from contextlib import redirect_stdout

import numpy as np

import support
from trellis_text.sampler import sample, timesteps


class SamplerTests(unittest.TestCase):
    def test_guidance_applies_only_inside_the_interval(self):
        calls = []

        def velocity(x, t, cond):
            calls.append((round(t), cond))
            return np.full(2, {"yes": 1.0, "no": 0.5}[cond])

        spec = {"name": "FlowEulerGuidanceIntervalSampler",
                "params": {"steps": 4, "cfg_strength": 3.0, "cfg_interval": [0.5, 0.8], "rescale_t": 1.0}}
        with redirect_stdout(io.StringIO()) as output:
            result = sample(velocity, np.zeros(2), "yes", "no", spec)
        self.assertEqual(calls, [(1000, "yes"), (750, "yes"), (750, "no"), (500, "yes"), (500, "no"), (250, "yes")])
        # Two plain steps with velocity 1 and two guided ones with 4 * 1 - 3 * 0.5.
        np.testing.assert_allclose(result, -0.25 * (1 + 2.5 + 2.5 + 1))
        self.assertEqual(output.getvalue().splitlines(), [f"=== progress {n}/4 ===" for n in range(5)])
        with self.assertRaisesRegex(ValueError, "sampler"):
            sample(velocity, 0, "yes", "no", dict(spec, name="Other"))

    def test_rescaled_timesteps(self):
        np.testing.assert_allclose(timesteps(2, 3.0), [1, 1.5 / 2, 0])


@unittest.skipUnless(support.HAS_TORCH and support.HAS_MLX, support.NEEDS_BOTH)
class BackendComparisonTests(unittest.TestCase):
    """Both backends give the same result for the same random weights."""

    def run_model(self, name, use_fp16):
        import mlx.core as mx
        import torch

        from trellis_text.mlx_backend import backend as mlx_backend
        from trellis_text.mlx_backend import models as mlx_models
        from trellis_text.mlx_backend import sparse as mlx_sparse
        from trellis_text.torch_backend import backend, models, sparse

        config, state = support.model_state(name, use_fp16)
        arrays = {key: mx.array(value.numpy()) for key, value in state.items()}
        dense = name.startswith("structure")
        if name == "structure_decoder":
            arrays = mlx_backend.channels_last(arrays)
        torch_model = backend.build(lambda: getattr(models, support.CLASSES[name])(**config), state)
        mlx_model = mlx_backend.build(getattr(mlx_models, support.CLASSES[name])(**config), arrays)

        rng = np.random.default_rng(7)
        condition = rng.standard_normal((9, support.COND)).astype(np.float32)
        condition = () if name.endswith("decoder") else (321.5, condition)
        if dense:
            x = rng.standard_normal((1, 8, 4, 4, 4)).astype(np.float32)
            inputs = torch.from_numpy(x), mx.array(x.transpose(0, 2, 3, 4, 1))
        else:
            cells = np.argwhere(rng.random((16,) * 3) < 0.04).astype(np.int32)
            x = rng.standard_normal((len(cells), 8)).astype(np.float32)
            inputs = (sparse.SparseTensor(torch.from_numpy(x), torch.from_numpy(cells)),
                      mlx_sparse.SparseTensor(mx.array(x), cells))
        with torch.inference_mode():
            expected = torch_model(inputs[0], *(torch.as_tensor(c) if np.ndim(c) else c for c in condition))
        actual = mlx_model(inputs[1], *(mx.array(c) if np.ndim(c) else c for c in condition))
        if name == "mesh_decoder":
            np.testing.assert_array_equal(actual.coords, expected.coords.numpy())
            actual, expected = actual.feats, expected.feats
            self.assertEqual(actual.shape[1], 53)
        actual, expected = np.array(actual), expected.numpy()
        if dense:
            actual = actual.transpose(0, 4, 1, 2, 3)
        self.assertEqual(actual.shape, expected.shape)
        self.assertGreater(np.abs(expected).max(), 1e-3)
        limit = 2e-2 if use_fp16 else 1e-4
        self.assertLess(np.abs(actual - expected).max(), limit * np.abs(expected).max())

    def test_models_match(self):
        for name in support.CONFIGS:
            for use_fp16 in (False, True):
                with self.subTest(model=name, use_fp16=use_fp16):
                    self.run_model(name, use_fp16)

    def test_text_encoders_match(self):
        import mlx.core as mx
        import torch

        from trellis_text.mlx_backend import backend as mlx_backend
        from trellis_text.mlx_backend import clip_text as mlx_clip
        from trellis_text.torch_backend import backend, clip_text

        state = support.random_state(lambda: clip_text.CLIPTextEncoder(support.CLIP))
        tokens = np.random.default_rng(1).integers(0, 64, (2, 77))
        expected = backend.build(lambda: clip_text.CLIPTextEncoder(support.CLIP), state)(torch.from_numpy(tokens))
        actual = mlx_backend.build(
            mlx_clip.CLIPTextEncoder(support.CLIP), {key: mx.array(v.numpy()) for key, v in state.items()}
        )(mx.array(tokens))
        np.testing.assert_allclose(np.array(actual), expected.numpy(), atol=1e-4)

    def test_weights_must_match_exactly(self):
        from trellis_text.mlx_backend import backend as mlx_backend
        from trellis_text.mlx_backend import models as mlx_models
        from trellis_text.torch_backend import backend, models

        config, state = support.model_state("structure_flow")
        state.pop("out_layer.bias")
        with self.assertRaisesRegex(RuntimeError, "out_layer.bias"):
            backend.build(lambda: models.StructureFlow(**config), state)
        with self.assertRaisesRegex(ValueError, "out_layer.bias"):
            mlx_backend.build(mlx_models.StructureFlow(**config), state)


if __name__ == "__main__":
    unittest.main()
