"""Both backends must compute the same, and the parts must fit together."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import tiny
from trellis2.models import FlowTransformer, ImageEncoder, StructureDecoder, VoxelDecoder
from trellis2.sampler import sample

HAS_MLX = importlib.util.find_spec("mlx") is not None


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "model"

    def compare(self, run, tolerance):
        """Run the network with PyTorch on the CPU and with MLX on the GPU."""
        expected = run(tiny.CpuOps())
        if not HAS_MLX:
            return expected
        from trellis2.backends.mlx_ops import MlxOps

        actual = run(MlxOps())
        self.assertEqual(actual.shape, expected.shape)
        self.assertGreater(float(expected.std()), 0.01)
        difference = float((actual - expected).abs().max() / expected.abs().max())
        self.assertLess(difference, tolerance)
        return expected

    def test_flow(self):
        for dtype, tolerance in (("float32", 1e-4), ("bfloat16", 0.05)):
            arguments = {**tiny.FLOW, "resolution": 8, "dtype": dtype}
            tiny.write_checkpoint(self.path, arguments, tiny.flow_tensors(arguments))
            coords = torch.randint(0, 8, (50, 3), dtype=torch.int32)
            latent, tokens = torch.randn(50, 8), torch.randn(9, 32)

            def run(ops):
                flow = FlowTransformer(ops, self.path)
                flow.place(coords)
                return flow(latent, 0.7, flow.condition(tokens))

            self.compare(run, tolerance)

    def test_structure_decoder(self):
        for half, tolerance in ((False, 1e-4), (True, 0.02)):
            arguments = {**tiny.STRUCTURE, "use_fp16": half}
            tiny.write_checkpoint(self.path, arguments, tiny.structure_tensors(arguments))
            latent = torch.randn(4, 4, 4, 8)
            result = self.compare(lambda ops: StructureDecoder(ops, self.path)(latent), tolerance)
            self.assertEqual(result.shape, (8, 8, 8))

    def test_voxel_decoder(self):
        coords = torch.unique(torch.randint(0, 8, (60, 3), dtype=torch.int32), dim=0)
        latent = torch.randn(len(coords), 8)
        for half, tolerance in ((False, 1e-4), (True, 0.05)):
            arguments = {**tiny.VOXELS, "use_fp16": half}
            tiny.write_checkpoint(self.path, arguments, tiny.voxel_tensors(arguments))
            _, voxels, splits = VoxelDecoder(tiny.CpuOps(), self.path)(latent, coords, 8)
            self.assertGreater(len(voxels), len(coords))
            self.assertEqual(len(torch.unique(voxels, dim=0)), len(voxels))
            self.assertLess(int(voxels.max()), 32)

            def run(ops):
                features, fine, made = VoxelDecoder(ops, self.path)(latent, coords, 8, splits)
                self.assertTrue(torch.equal(fine, voxels))
                return features

            self.compare(run, tolerance)
            # A small budget computes a convolution in many pieces.
            whole = run(tiny.CpuOps())
            pieces = tiny.CpuOps()
            pieces.conv_budget = 100_000
            self.assertTrue(torch.allclose(run(pieces), whole, atol=1e-2 if half else 1e-5))

    def test_image_encoder(self):
        directory = Path(self.folder.name) / "dinov3"
        tiny.write_dinov3(directory)
        pixels = torch.randn(3, 48, 80)
        result = self.compare(lambda ops: ImageEncoder(ops, directory)(pixels), 1e-4)
        self.assertEqual(result.shape, (1 + 4 + 15, 32))

    def test_unsupported_options_are_refused(self):
        arguments = {**tiny.FLOW, "resolution": 8, "pe_mode": "ape"}
        tiny.write_checkpoint(self.path, arguments, tiny.flow_tensors(arguments))
        with self.assertRaisesRegex(ValueError, "pe_mode"):
            FlowTransformer(tiny.CpuOps(), self.path)


class SamplerTest(unittest.TestCase):
    def test_a_constant_flow_is_followed_exactly(self):
        noise, target = torch.randn(20, 4), torch.randn(20, 4)
        steps = []
        result = sample(
            lambda x, t, conditioned: noise - target, noise, steps=5, rescale_t=3.0,
            guidance_strength=1.0, on_step=lambda: steps.append(1),
        )
        self.assertTrue(torch.allclose(result, target, atol=1e-5))
        self.assertEqual(len(steps), 5)

    def test_guidance_applies_inside_its_interval(self):
        asked = []

        def predict(x, t, conditioned):
            asked.append((t, conditioned))
            return x * (1.0 if conditioned else 0.5)

        sample(
            predict, torch.randn(20, 4), steps=4, rescale_t=1.0, guidance_strength=2.0,
            guidance_rescale=0.5, guidance_interval=(0.5, 0.8),
        )
        self.assertEqual([t for t, conditioned in asked if conditioned], [1.0, 0.75, 0.5, 0.25])
        self.assertEqual([t for t, conditioned in asked if not conditioned], [0.75, 0.5])


if __name__ == "__main__":
    unittest.main()
