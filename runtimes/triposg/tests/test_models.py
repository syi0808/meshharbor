"""The networks give the same results in MLX and in PyTorch."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import tiny
from triposg.backends.torch_ops import TorchOps
from triposg.models import FlowTransformer, ImageEncoder, ShapeDecoder, Weights, cubic

HAS_MLX = importlib.util.find_spec("mlx") is not None


def close(actual, expected, tolerance):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance * np.abs(expected).max())


class ModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.model = Path(folder.name)
        tiny.write_model(cls.model)
        cls.random = np.random.default_rng(0)

    def normal(self, *shape):
        return self.random.standard_normal(shape).astype(np.float32)

    def backends(self):
        from triposg.backends.mlx_ops import MlxOps

        return TorchOps("cpu"), MlxOps()

    @unittest.skipUnless(HAS_MLX, "needs MLX")
    def test_image_encoder(self):
        pixels = self.normal(3, 56, 42)
        expected, actual = (
            ops.numpy(ImageEncoder(ops, self.model / "image_encoder_dinov2")(pixels))
            for ops in self.backends()
        )
        self.assertEqual(expected.shape, (1, 1 + 4 * 3, 32))
        close(actual, expected, 1e-4)

    @unittest.skipUnless(HAS_MLX, "needs MLX")
    def test_flow_transformer(self):
        latent, features = self.normal(2, 20, 8), self.normal(2, 7, 32)
        for dtype, tolerance in (("float32", 1e-4), ("float16", 2e-2)):
            results = []
            for ops in self.backends():
                network = FlowTransformer(ops, self.model / "transformer", dtype)
                contexts = network.contexts(ops.array(features))
                results.append(ops.numpy(network(ops.array(latent), 640.0, contexts)))
            self.assertEqual(results[0].shape, latent.shape)
            self.assertEqual(results[0].dtype, np.float32)
            close(results[1], results[0], tolerance)

    @unittest.skipUnless(HAS_MLX, "needs MLX")
    def test_shape_decoder(self):
        latent, points = self.normal(1, 20, 8), self.normal(1000, 3)
        expected, actual = (
            ShapeDecoder(ops, self.model / "vae", "float32").field(ops.array(latent))(points)
            for ops in self.backends()
        )
        self.assertEqual(expected.shape, (1000,))
        close(actual, expected, 1e-4)

    def test_points_do_not_depend_on_each_other(self):
        ops = TorchOps("cpu")
        ops.points = 64
        latent, points = self.normal(1, 20, 8), self.normal(1000, 3)
        field = ShapeDecoder(ops, self.model / "vae", "float32").field(ops.array(latent))
        close(np.concatenate([field(points[:7]), field(points[7:])]), field(points), 1e-5)

    def test_heads_split_the_joined_projections(self):
        weights = Weights(TorchOps("cpu"), self.model / "vae", "diffusion_pytorch_model.safetensors", "float32")
        q, k, v = (torch.arange(6.0).reshape(1, 1, 6) + 10 * i for i in range(3))
        # Joined: 0-5, 10-15, 20-25. Two heads of nine numbers, each with three parts.
        parts = weights.heads([q, k, v], 2)
        self.assertEqual([part[0, 0].tolist() for part in parts], [
            [[0, 1, 2], [13, 14, 15]], [[3, 4, 5], [20, 21, 22]], [[10, 11, 12], [23, 24, 25]],
        ])

    def test_positions_are_resized_as_pytorch_does(self):
        grid = torch.from_numpy(self.normal(1, 4, 37, 37))
        expected = torch.nn.functional.interpolate(grid, size=(16, 20), mode="bicubic", align_corners=False)
        actual = np.einsum("ri,cj,wij->wrc", cubic(37, 16), cubic(37, 20), grid[0].numpy())
        close(actual, expected[0].numpy(), 1e-5)
        np.testing.assert_allclose(cubic(37, 37), np.eye(37), atol=1e-6)

    def test_unknown_variants_are_refused(self):
        weights = Weights(TorchOps("cpu"), self.model / "vae", "diffusion_pytorch_model.safetensors", "float32")
        with self.assertRaisesRegex(ValueError, "embedding_type='frequency'"):
            weights.require(embedding_type="other")


if __name__ == "__main__":
    unittest.main()
