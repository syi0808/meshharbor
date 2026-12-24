import tempfile
import unittest
from pathlib import Path

import numpy as np
import support  # noqa: F401
from geosam2 import checkpoint


class CheckpointTest(unittest.TestCase):
    def test_adapters_change_queries_and_values(self):
        name = "image_encoder.trunk.blocks.0.attn.qkv."
        state = {
            f"{name}qkv.weight": np.zeros((6, 3), dtype=np.float32), f"{name}qkv.bias": np.ones(6),
            f"{name}linear_a_q.weight": np.ones((1, 3)), f"{name}linear_b_q.weight": np.full((2, 1), 2.0),
            f"{name}linear_a_v.weight": np.ones((1, 3)), f"{name}linear_b_v.weight": np.full((2, 1), 5.0),
        }
        merged = checkpoint.merge_adapters(state)
        self.assertEqual(sorted(merged), [f"{name}bias", f"{name}weight"])
        self.assertEqual(merged[f"{name}weight"][:, 0].tolist(), [2, 2, 0, 0, 5, 5])

    def test_names(self):
        try:
            import torch
        except ImportError as error:
            raise unittest.SkipTest(f"needs PyTorch to write a checkpoint: {error}") from error
        weight = torch.arange(6.0).reshape(2, 3)
        names = {
            "image_encoder.trunk.patch_embed.proj.weight": "image_encoder.patch_embed.weight",
            "pos_map_encoder.trunk.pos_embed": "pos_map_encoder.pos_embed",
            "pos_map_encoder.neck.convs.2.conv.bias": "pos_map_encoder.convs.2.bias",
            "sam_mask_decoder.conv_s0.weight": "sam_mask_decoder.conv_s0.weight",
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "weights.pt"
            torch.save({"model": dict.fromkeys([*names, "no_mem_pos_enc"], weight)}, path)
            state = checkpoint.load(path)
        self.assertEqual(sorted(state), sorted(names.values()))
        for value in state.values():
            np.testing.assert_array_equal(value, weight.numpy())


if __name__ == "__main__":
    unittest.main()
