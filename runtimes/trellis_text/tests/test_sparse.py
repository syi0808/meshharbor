import unittest
from unittest.mock import patch

import numpy as np

import support


def random_cells(rng, size, share):
    cells = np.argwhere(rng.random((size,) * 3) < share).astype(np.int32)
    rng.shuffle(cells)
    return cells


def dense_conv(cells, features, weight, bias, dilation=1):
    """A dense conv3d over the grid, read at the active cells."""
    import torch

    index = torch.from_numpy(cells - cells.min(axis=0)).long().T
    volume = torch.zeros(1, features.shape[1], *(index.amax(1) + 1), dtype=torch.float64)
    volume[0, :, index[0], index[1], index[2]] = features.double().T
    out = torch.nn.functional.conv3d(
        volume, weight.double().permute(0, 4, 1, 2, 3), bias.double(),
        padding=weight.shape[1] // 2 * dilation, dilation=dilation)
    return out[0, :, index[0], index[1], index[2]].T


def masked_attention(q, k, v, window):
    """Attention over all rows with a mask that only allows pairs in the same window."""
    import torch

    q, k, v = (x.double().transpose(0, 1) for x in (q, k, v))
    scores = q @ k.transpose(1, 2) / q.shape[-1] ** 0.5
    same = (window[:, None] == window[None]).all(-1)
    return (scores.masked_fill(~same, -torch.inf).softmax(-1) @ v).transpose(0, 1)


@unittest.skipUnless(support.HAS_TORCH, support.NEEDS_TORCH)
class TorchSparseTests(unittest.TestCase):
    def setUp(self):
        import torch

        from trellis_text.torch_backend import layers, sparse, sparse_conv
        self.torch, self.layers, self.sparse, self.conv = torch, layers, sparse, sparse_conv
        self.rng = np.random.default_rng(3)
        torch.manual_seed(3)

    def test_convolution_matches_dense_conv3d(self):
        torch = self.torch
        for kernel, dilation, share in ((3, 1, 0.1), (3, 2, 0.3), (5, 1, 0.2), (3, 1, 1.0)):
            cells = random_cells(self.rng, 9, share) - 4
            features = torch.randn(len(cells), 5)
            weight, bias = torch.randn(7, kernel, kernel, kernel, 5), torch.randn(7)
            table = self.conv.neighbor_table(torch.from_numpy(cells), kernel, dilation)
            expected = dense_conv(cells, features, weight, bias, dilation)
            for limit in (self.conv.CHUNK_VALUES, 100, 1):
                with self.subTest(kernel=kernel, dilation=dilation, share=share, limit=limit), \
                        patch.object(self.conv, "CHUNK_VALUES", limit):
                    actual = self.conv.sparse_conv3d(features, table, weight, bias)
                    torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)

    def test_half_precision_is_summed_in_float32(self):
        torch = self.torch
        cells = random_cells(self.rng, 6, 0.5)
        features, weight = torch.randn(len(cells), 16).half(), torch.randn(8, 3, 3, 3, 16).half()
        table = self.conv.neighbor_table(torch.from_numpy(cells), 3)
        actual = self.conv.sparse_conv3d(features, table, weight, torch.zeros(8).half())
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(
            actual.double(), dense_conv(cells, features, weight, torch.zeros(8)), atol=2e-2, rtol=2e-3)

    def test_neighbors_far_apart_and_at_the_grid_edge_do_not_alias(self):
        torch = self.torch
        cells = torch.tensor([[0, 0, 1023], [0, 1, 0], [1023, 1023, 1023], [0, 0, 1022]])
        table = self.conv.neighbor_table(cells, 3)
        self.assertEqual(table[:, 13].tolist(), [0, 1, 2, 3])
        self.assertEqual((table >= 0).sum(1).tolist(), [2, 1, 1, 2])
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.conv.neighbor_table(torch.tensor([[1, 2, 3], [1, 2, 3]]), 3)

    def test_unit_kernel_is_read_the_way_spconv_reads_it(self):
        torch = self.torch
        features, weight, bias = torch.randn(4, 3), torch.randn(2, 1, 1, 1, 3), torch.randn(2)
        actual = self.conv.sparse_conv3d(features, None, weight, bias)
        torch.testing.assert_close(actual, features @ weight.flatten().view(3, 2) + bias)

    def test_windowed_attention_matches_a_masked_reference(self):
        torch = self.torch
        cells = torch.from_numpy(random_cells(self.rng, 12, 0.2))
        q, k, v = torch.randn(3, len(cells), 2, 8).unbind(0)
        for shift in (0, 4):
            actual = self.layers.windowed_attention(q, k, v, *self.layers.window_order(cells, 8, shift))
            expected = masked_attention(q, k, v, (cells + shift) // 8)
            torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)
        everything = torch.zeros(len(cells), 1)
        torch.testing.assert_close(
            self.layers.attention(q, k, v).double(), masked_attention(q, k, v, everything), atol=1e-5, rtol=1e-5)

    def test_downsample_counts_its_zero_start_and_upsample_undoes_the_cells(self):
        torch = self.torch
        x = self.sparse.SparseTensor(
            torch.tensor([[3.0], [6.0], [5.0]]), torch.tensor([[1, 1, 1], [0, 0, 0], [2, 0, 0]]))
        coarse = self.sparse.downsample(x)
        self.assertEqual(coarse.coords.tolist(), [[0, 0, 0], [1, 0, 0]])
        self.assertEqual(coarse.feats.tolist(), [[3.0], [2.5]])
        fine = self.sparse.upsample(coarse)
        self.assertIs(fine.coords, x.coords)
        self.assertEqual(fine.feats.tolist(), [[3.0], [3.0], [2.5]])


@unittest.skipUnless(support.HAS_TORCH and support.HAS_MLX, support.NEEDS_BOTH)
class MlxSparseTests(unittest.TestCase):
    def test_layers_match_pytorch(self):
        import mlx.core as mx
        import torch

        from trellis_text.mlx_backend import layers, sparse
        from trellis_text.torch_backend import sparse_conv

        rng = np.random.default_rng(5)
        torch.manual_seed(5)
        cells = random_cells(rng, 10, 0.2)
        np.testing.assert_array_equal(
            np.array(sparse.neighbor_table(cells)),
            sparse_conv.neighbor_table(torch.from_numpy(cells), 3).numpy())
        features, bias = torch.randn(len(cells), 5), torch.randn(7)
        for kernel in (1, 3):
            weight = torch.randn(7, kernel, kernel, kernel, 5)
            layer = sparse.SparseConv3d(5, 7, kernel)
            layer.conv.weight, layer.conv.bias = mx.array(weight.numpy()), mx.array(bias.numpy())
            actual = layer(sparse.SparseTensor(mx.array(features.numpy()), cells)).feats
            table = sparse_conv.neighbor_table(torch.from_numpy(cells), kernel)
            expected = sparse_conv.sparse_conv3d(features, table, weight, bias)
            np.testing.assert_allclose(np.array(actual), expected.numpy(), atol=1e-5)

        q, k, v = torch.randn(3, len(cells), 2, 8).unbind(0)
        for shift in (0, 4):
            actual = layers.windowed_attention(
                *(mx.array(x.numpy()) for x in (q, k, v)), layers.window_rows(cells, 8, shift))
            expected = masked_attention(q, k, v, (torch.from_numpy(cells) + shift) // 8)
            np.testing.assert_allclose(np.array(actual), expected.numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
