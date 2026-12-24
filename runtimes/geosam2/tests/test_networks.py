"""The MLX and PyTorch networks give the same answers with the same random weights."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geosam2 import encodings  # noqa: E402
from geosam2.config import ABSENT, Config  # noqa: E402

try:
    import mlx.core as mx
    import torch
    from torch.nn import functional as F
except ImportError as error:
    raise unittest.SkipTest(f"needs both MLX and PyTorch: {error}") from error

from geosam2 import mlx_network, torch_network  # noqa: E402

SIZE = 128
SMALL = Config(image_size=SIZE, width=16, heads=2, stages=(1, 1, 2, 1), global_blocks=(3,))


class NetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        torch.set_num_threads(4)
        state = {}
        for name, value in torch_network.Network(SMALL).state_dict().items():
            # Tables start at zero, which would hide where they are used.
            state[name] = (value if value.any() else 0.1 * torch.randn_like(value)).numpy()
        cls.networks = [mlx_network.Network.load(state, SMALL), torch_network.Network.load(state, "cpu", SMALL)]
        random = np.random.default_rng(1)
        cls.pictures = random.normal(size=(2, SIZE, SIZE, 3)).astype(np.float32)
        cls.mask = np.zeros((SIZE, SIZE), dtype=bool)
        cls.mask[30:70, 40:90] = True
        cls.features = [network.encode(*cls.pictures) for network in cls.networks]

    def assert_same(self, one, other):
        for mine, reference in zip(one, other, strict=True):
            np.testing.assert_allclose(np.array(mine), np.asarray(reference), atol=2e-3, rtol=2e-3)

    def answers(self, method, *arguments, **options):
        return [getattr(network, method)(features, *arguments, **options)
                for network, features in zip(self.networks, self.features)]

    def test_encoders(self):
        for mine, reference in zip(*self.features, strict=True):
            np.testing.assert_allclose(np.array(mine).transpose(0, 3, 1, 2), reference.numpy(), atol=1e-3)

    def test_clicks(self):
        self.assert_same(*self.answers("click", [(40, 50)], [1]))
        self.assert_same(*self.answers("click", [(40, 50), (90, 20)], [1, 0]))

    def test_mask_and_memories(self):
        answers = self.answers("show", self.mask)
        self.assert_same(*answers)
        for memories, pointers in (([6], [1]), ([6, 0, 1, 4], [1, 2, 5]), ([6, 2], [])):
            tracked = [
                network.track(features, [(slot, memory) for slot in memories],
                              [(age, pointer) for age in pointers], span=12)
                for network, features, (_, memory, pointer) in zip(self.networks, self.features, answers)
            ]
            self.assert_same(*tracked)

    def test_a_view_without_the_part(self):
        answers = []
        for network, features in zip(self.networks, self.features):
            head = network.sam_mask_decoder.pred_obj_score_head.layers[-1]
            kept, head.bias = head.bias, (
                mx.array([-1e6]) if isinstance(head.bias, mx.array) else torch.nn.Parameter(torch.tensor([-1e6])))
            answers.append(network.click(features, [(40, 50)], [1]))
            head.bias = kept
        self.assertTrue((answers[0][0] == ABSENT).all())
        self.assert_same(*answers)


class EncodingTest(unittest.TestCase):
    def test_resize_weights_match_pytorch(self):
        picture = torch.randn(1, 1, 14, 14, generator=torch.Generator().manual_seed(1))
        for weights, options in (
            (encodings.cubic_weights(14, 32), {"mode": "bicubic"}),
            (encodings.linear_weights(14, 56), {"mode": "bilinear"}),
        ):
            expected = F.interpolate(picture, size=(len(weights),) * 2, **options)[0, 0].numpy()
            np.testing.assert_allclose(weights @ picture[0, 0].numpy() @ weights.T, expected, atol=1e-5)
        picture = torch.randn(1, 1, 64, 64, generator=torch.Generator().manual_seed(1))
        weights = encodings.linear_weights(64, 16)
        expected = F.interpolate(picture, size=(16, 16), mode="bilinear", antialias=True)[0, 0].numpy()
        np.testing.assert_allclose(weights @ picture[0, 0].numpy() @ weights.T, expected, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
