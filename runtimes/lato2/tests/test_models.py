import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import support
from lato2 import checkpoints, models
from lato2.errors import Rejected
from lato2.layers import SparseTensor
from lato2.models.topology import vertex_pairs


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        inference = torch.inference_mode()
        inference.__enter__()
        self.addCleanup(inference.__exit__, None, None, None)

    def test_only_the_training_parts_of_a_checkpoint_are_ignored(self):
        args, state = support.CONFIGS["topology_decoder"], support.model_state("topology_decoder")
        unused = {"encoder.z_proj.weight": torch.zeros(1), "point_net.fc.bias": torch.zeros(1)}
        checkpoints.build(models.TopologyDecoder, args, {**state, **unused})
        for changed in ({**state, "decoder.other": torch.zeros(1)}, dict(list(state.items())[1:]),
                        {**state, "decoder.input_proj.bias": torch.zeros(3)}):
            with self.assertRaises(RuntimeError):
                checkpoints.build(models.TopologyDecoder, args, changed)

    def test_other_architectures_are_refused(self):
        for name, changes in (("vertex_flow", dict(pe_mode="ape")), ("vertex_flow", dict(use_density=False)),
                              ("structure_flow", dict(patch_size=2)), ("vertex_decoder", dict(attn_mode="full")),
                              ("topology_flow", dict(cond_in_dim=0)), ("voxel_encoder", dict(in_channels=4))):
            with self.subTest(name=name, **changes), self.assertRaisesRegex(ValueError, "Unsupported LATO.2 model"):
                support.CLASSES[name](**{**support.CONFIGS[name], **changes})

    def test_image_features_take_one_image_of_the_trained_size(self):
        model = checkpoints.build(
            models.DinoV2, support.DINO_ARGS, support.random_state(models.DinoV2, support.DINO_ARGS))
        image = torch.randint(256, (518, 518, 3), dtype=torch.uint8)
        features = model(image)
        self.assertEqual(features.shape, (1 + 2 + 37 * 37, support.COND))
        torch.testing.assert_close(features.mean(-1), torch.zeros(len(features)), atol=1e-5, rtol=0)
        for wrong in (image[:-14], image.float()):
            with self.assertRaisesRegex(ValueError, "518x518"):
                model(wrong)

    def decoder(self, first, children):
        """A vertex decoder whose scores lie around the logits `first` and `children`."""
        state = support.model_state("vertex_decoder")
        state["vtx_pruning_head.mlp.2.bias"].fill_(first)
        state["decoder_vtx.0.upsample.pruning_head.mlp.2.bias"].fill_(children)
        return checkpoints.build(models.VertexDecoder, support.CONFIGS["vertex_decoder"], state)

    def test_vertex_decoder_keeps_a_child_of_every_cell(self):
        cells = torch.from_numpy(np.argwhere(np.random.default_rng(1).random((8, 8, 8)) < 0.1))
        latent = SparseTensor(torch.randn(len(cells), 8), cells)
        every = self.decoder(20.0, 20.0)(latent, 0.5)
        self.assertEqual(len(every.coords), 8 * len(cells))
        single = self.decoder(20.0, -20.0)(latent, 0.5)
        # The best child of each cell stays, in the order of the cells.
        self.assertTrue(torch.equal(single.coords // 2, cells))
        with patch("builtins.print") as log:
            few = self.decoder(-20.0, 20.0)(latent, 0.5)
        self.assertIn("The best 2 are used", log.call_args.args[0])
        self.assertEqual(len(few.coords), 16)

    def test_too_many_cells_reject_the_sample_before_they_are_split(self):
        cells = torch.tensor([[1, 2, 3], [3, 2, 1], [4, 4, 4]])
        with patch("lato2.models.vertex.MAX_LEVEL_CELLS", 2), self.assertRaisesRegex(Rejected, "kept 3 cells"):
            self.decoder(20.0, 20.0)(SparseTensor(torch.randn(3, 8), cells), 0.5)

    def test_not_finite_scores_reject_the_sample(self):
        cells = torch.tensor([[1, 2, 3], [3, 2, 1]])
        with self.assertRaisesRegex(Rejected, "vertex decoder produced NaN"):
            self.decoder(0, 0)(SparseTensor(torch.full((2, 8), torch.nan), cells), 0.5)

    def test_pairs_are_those_of_triu_indices(self):
        for count in (0, 1, 2, 3, 7, 200):
            pairs = [torch.stack(pair) for pair in vertex_pairs(count, 11, "cpu")]
            actual = torch.cat(pairs, dim=1) if pairs else torch.empty((2, 0), dtype=torch.int64)
            self.assertTrue(torch.equal(actual, torch.triu_indices(count, count, offset=1)))
            self.assertTrue(all(pair.shape[1] <= 11 for pair in pairs))

    def test_topology_decoder_returns_the_pairs_above_the_threshold(self):
        model, z = support.build("topology_decoder"), torch.randn(20, 8)
        vertices = torch.randint(16, (20, 3))
        self.assertEqual(model(z, vertices, threshold=100.0).shape, (0, 2))
        everything = model(z, vertices, threshold=-100.0, pairs_per_step=7)
        self.assertEqual(everything.tolist(), torch.triu_indices(20, 20, offset=1).T.tolist())
        some = model(z, vertices)
        self.assertTrue({tuple(pair) for pair in some.tolist()} < {tuple(pair) for pair in everything.tolist()})

    def test_topology_flow_limits_the_vertices(self):
        with self.assertRaisesRegex(ValueError, "at most 600 vertices"):
            support.build("topology_flow")(torch.zeros(601, 8), 0.0, torch.zeros(601, 3), torch.zeros(1, 24))


class Files(unittest.TestCase):
    def test_a_mode_needs_only_its_own_files(self):
        nowhere = Path("nowhere")
        mesh = set(checkpoints.missing_files(nowhere, "mesh"))
        cut_out = set(checkpoints.missing_files(nowhere, "image", cut_out=True))
        image = set(checkpoints.missing_files(nowhere, "image"))
        self.assertEqual(len(mesh), 7)
        self.assertEqual({path.split("/")[0] for path in cut_out - mesh}, {"trellis"})
        self.assertEqual({path.split("/")[0] for path in image - cut_out}, {"rembg"})
        self.assertTrue(mesh < cut_out < image)


if __name__ == "__main__":
    unittest.main()
