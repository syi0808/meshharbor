import unittest
from unittest.mock import patch

import numpy as np
import torch

import support  # noqa: F401
from lato2 import layers, sparse_conv


def random_cells(rng, size, share):
    cells = np.argwhere(rng.random((size,) * 3) < share).astype(np.int32)
    rng.shuffle(cells)
    return torch.from_numpy(cells)


def dense_conv(cells, features, weight, bias, dilation=1):
    """A dense conv3d over the grid, read at the active cells."""
    index = (cells - cells.amin(0)).long().T
    volume = torch.zeros(1, features.shape[1], *(index.amax(1) + 1), dtype=torch.float64)
    volume[0, :, index[0], index[1], index[2]] = features.double().T
    out = torch.nn.functional.conv3d(
        volume, weight.double().permute(0, 4, 1, 2, 3), bias.double(),
        padding=weight.shape[1] // 2 * dilation, dilation=dilation)
    return out[0, :, index[0], index[1], index[2]].T


def masked_attention(q, k, v, window):
    """Attention over all rows with a mask that only allows pairs in the same window."""
    q, k, v = (x.double().transpose(0, 1) for x in (q, k, v))
    scores = q @ k.transpose(1, 2) / q.shape[-1] ** 0.5
    same = (window[:, None] == window[None]).all(-1)
    return (scores.masked_fill(~same, -torch.inf).softmax(-1) @ v).transpose(0, 1)


class SparseTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        torch.manual_seed(3)

    def test_convolution_matches_dense_conv3d(self):
        for kernel, dilation, share in ((3, 1, 0.1), (3, 2, 0.3), (5, 1, 0.2), (3, 1, 1.0)):
            cells = random_cells(self.rng, 9, share) - 4
            features = torch.randn(len(cells), 5)
            weight, bias = torch.randn(7, kernel, kernel, kernel, 5), torch.randn(7)
            table = sparse_conv.neighbor_table(cells, kernel, dilation)
            expected = dense_conv(cells, features, weight, bias, dilation)
            for limit in (sparse_conv.CHUNK_VALUES, 100, 1):
                with self.subTest(kernel=kernel, dilation=dilation, share=share, limit=limit), \
                        patch.object(sparse_conv, "CHUNK_VALUES", limit):
                    actual = sparse_conv.sparse_conv3d(features, table, weight, bias)
                    torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)

    def test_layer_convolves_in_float32_inside_autocast(self):
        cells = random_cells(self.rng, 6, 0.5)
        layer = sparse_conv.SparseConv3d(16, 8, 3).requires_grad_(False)
        layer.conv.weight.normal_()
        layer.conv.bias.normal_()
        features = torch.randn(len(cells), 16).bfloat16()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = layer(layers.SparseTensor(features, cells)).feats
        expected = dense_conv(cells, features, layer.conv.weight, layer.conv.bias)
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, expected.float().bfloat16(), atol=1e-2, rtol=8e-3)

    def test_neighbors_far_apart_and_at_the_grid_edge_do_not_alias(self):
        cells = torch.tensor([[0, 0, 1023], [0, 1, 0], [1023, 1023, 1023], [0, 0, 1022]])
        table = sparse_conv.neighbor_table(cells, 3)
        self.assertEqual(table[:, 13].tolist(), [0, 1, 2, 3])
        self.assertEqual((table >= 0).sum(1).tolist(), [2, 1, 1, 2])
        with self.assertRaisesRegex(ValueError, "distinct"):
            sparse_conv.neighbor_table(torch.tensor([[1, 2, 3], [1, 2, 3]]), 3)

    def test_unit_kernel_is_read_the_way_spconv_reads_it(self):
        features, weight, bias = torch.randn(4, 3), torch.randn(2, 1, 1, 1, 3), torch.randn(2)
        actual = sparse_conv.sparse_conv3d(features, None, weight, bias)
        torch.testing.assert_close(actual, features @ weight.flatten().view(3, 2) + bias)

    def test_attention_matches_a_masked_reference(self):
        cells = random_cells(self.rng, 12, 0.2)
        q, k, v = torch.randn(3, len(cells), 2, 8).unbind(0)
        sdpa = layers.DotProductAttention()
        for shift in (0, 4):
            actual = layers.attend_windows(sdpa, q, k, v, *layers.window_order(cells, 8, shift))
            expected = masked_attention(q, k, v, (cells + shift) // 8)
            torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)
        everything = torch.zeros(len(cells), 1)
        torch.testing.assert_close(
            layers.attend(sdpa, q, k, v).double(), masked_attention(q, k, v, everything), atol=1e-5, rtol=1e-5)

    def test_rotation_turns_each_pair_by_its_axis_and_leaves_the_rest(self):
        coords = torch.tensor([[1, 0, 0], [0, 2, 0], [0, 0, 3], [5, 6, 7]])
        x = torch.randn(4, 2, 64)
        rotated = layers.rotate(x, layers.rotary_phases(coords, 64))
        # Ten pairs for each axis, and two pairs that stay.
        torch.testing.assert_close(rotated[..., 60:], x[..., 60:])
        torch.testing.assert_close(rotated[0, :, 20:], x[0, :, 20:])
        angle = torch.tensor(2.0)
        a, b = x[1, :, 20], x[1, :, 21]
        torch.testing.assert_close(rotated[1, :, 20], a * angle.cos() - b * angle.sin())
        torch.testing.assert_close(rotated[1, :, 21], a * angle.sin() + b * angle.cos())
        torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))

    def test_subdivision_lists_the_eight_children_of_each_cell(self):
        x = layers.subdivide(layers.SparseTensor(torch.tensor([[1.0], [2.0]]), torch.tensor([[0, 0, 1], [3, 2, 1]])))
        self.assertEqual(x.coords[:3].tolist(), [[0, 0, 2], [0, 0, 3], [0, 1, 2]])
        self.assertEqual(x.coords[-1].tolist(), [7, 5, 3])
        self.assertEqual(x.feats[:, 0].tolist(), [1.0] * 8 + [2.0] * 8)


if __name__ == "__main__":
    unittest.main()
