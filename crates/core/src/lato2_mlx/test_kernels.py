import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import mlx_kernels as kernels
from mesh_conditioning import WhiteModelRenderer, mesh_voxels


class SparseInput:
    def __init__(self, features, coords):
        self.feats = features
        self.coords = coords
        self.shape = (1, features.shape[-1])
        self.cache = {}

    def replace(self, features):
        return SparseInput(features, self.coords)

    def get_spatial_cache(self, key):
        return self.cache.get(key)

    def register_spatial_cache(self, key, value):
        self.cache[key] = value


class RotaryPositionEmbedder:
    """Reference for the pinned V-Flow's three spatial axes and 64-wide heads."""
    freq_dim = 10

    def __init__(self):
        self.freqs = 1.0 / (10000 ** (torch.arange(10) / 10))

    def _get_phases(self, indices):
        angles = torch.outer(indices, self.freqs)
        return torch.polar(torch.ones_like(angles), angles)

    def __call__(self, q, k, coords):
        phase = self._get_phases(coords.flatten()).reshape(len(q), 1, 30)

        def rotate(x):
            pairs = torch.view_as_complex(x[..., :60].reshape(len(x), 12, 30, 2))
            return torch.cat((torch.view_as_real(pairs * phase).flatten(-2), x[..., 60:]), dim=-1)

        return rotate(q), rotate(k)


class SparseMultiHeadRMSNorm:
    scale = 8.0

    def __init__(self):
        self.gamma = torch.randn(12, 64)

    def __call__(self, x):
        return F.normalize(x, dim=-1) * self.gamma * self.scale


def vertex_heads_fixture():
    layer = SimpleNamespace(
        rope=RotaryPositionEmbedder(), q_rms_norm=SparseMultiHeadRMSNorm(), k_rms_norm=SparseMultiHeadRMSNorm(),
    )
    source = SparseInput(torch.randn(173, 768), torch.randint(64, (173, 4), dtype=torch.int32))
    source.coords[:, 0] = 0
    return kernels.VertexAttention(layer).eval(), source


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Silicon and Metal")
class MlxKernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        mx.set_default_device(mx.gpu)

    def test_linear_and_volume_convolutions(self):
        pairs = [
            (kernels.linear, nn.Linear(8, 5), torch.randn(3, 7, 8)),
            (kernels.conv3d, nn.Conv3d(4, 8, 3, padding=1, stride=2), torch.randn(1, 4, 8, 6, 7)),
            (kernels.conv_transpose3d, nn.ConvTranspose3d(4, 8, 3, padding=1, stride=2, output_padding=1),
             torch.randn(1, 4, 3, 4, 5)),
        ]
        with torch.no_grad():
            for implementation, layer, source in pairs:
                torch.testing.assert_close(implementation(layer, source), layer(source), rtol=0.01, atol=0.002)

    def test_attention_masks_and_packed_batch_boundaries(self):
        tensor = torch.randn(2, 3, 7, 16)
        mask = torch.ones((2, 1, 1, 7), dtype=torch.bool)
        mask[..., -2:] = False
        torch.testing.assert_close(
            kernels.attention(tensor, tensor, tensor, mask),
            F.scaled_dot_product_attention(tensor, tensor, tensor, mask),
            atol=0.002, rtol=0.01,
        )
        packed = tensor.transpose(1, 2).reshape(14, 3, 16)
        offsets = torch.tensor([0, 7, 14])
        output = kernels.flash_varlen(packed, packed, packed, offsets, offsets, 7, 7)
        expected = F.scaled_dot_product_attention(tensor, tensor, tensor).transpose(1, 2).reshape(14, 3, 16)
        torch.testing.assert_close(output, expected, atol=0.002, rtol=0.01)

    def test_strided_projection_import_and_independent_torch_storage(self):
        packed = torch.randn(2, 257, 3, 4, 32)
        view = packed[:, :, 1].transpose(1, 2)
        actual = kernels.array(view)
        expected = mx.array(view.numpy(), dtype=mx.float16)
        self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
        for dtype in (torch.float16, torch.float32):
            result = kernels.tensor(actual, dtype)
            self.assertTrue(torch.equal(result, view.half().to(dtype)))
            result.zero_()
            self.assertTrue(mx.array_equal(actual, expected).item())

    def test_gelu_table_matches_every_finite_half_input(self):
        values = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.float16))
        finite = values[torch.isfinite(values)].float()
        for mode in ("tanh", "none"):
            expected = kernels.array(F.gelu(finite, approximate=mode))
            actual = mx.take(kernels._gelu_table(mode), kernels.array(finite).view(mx.uint16))
            self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", kernels.linear)
    def test_topology_connections_preserve_both_orders_and_edge_threshold(self):
        class TopologyVAE(nn.Module):
            pass

        class TopologyConnectionPredictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 1))

            def forward(self, u, v):
                uv = self.mlp(torch.cat((u, v), dim=-1))
                vu = self.mlp(torch.cat((v, u), dim=-1))
                return ((uv + vu) / 2.0).squeeze(-1)

        model = TopologyVAE()
        original = model.connection_predictor = TopologyConnectionPredictor()
        kernels.prepare_model(model)
        optimized = model.eval().connection_predictor
        self.assertIsInstance(optimized, kernels.TopologyConnections)
        for count in (1, 137, 20000):
            u, v = torch.randn(1, count, 2, 64).unbind(2)
            expected = original(u, v)
            actual = optimized(u, v)
            self.assertEqual(actual.shape, (1, count))
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(optimized(v, u), expected))
            self.assertTrue(torch.equal(actual > 0, expected > 0))
        self.assertTrue(torch.equal(optimized(u.half(), v.half()), original(u.half(), v.half())))
        other = model.connection_predictor = TopologyConnectionPredictor()
        other.mlp[1] = nn.GELU(approximate="tanh")
        kernels.prepare_model(model)
        self.assertIs(model.connection_predictor, other)

    @torch.no_grad()
    def test_flow_selection_leaves_other_activations_and_packed_batches_alone(self):
        class TopologySiTFlow:
            pass

        flow = TopologySiTFlow()
        flow.blocks = [
            SimpleNamespace(mlp=nn.Sequential(nn.Linear(8, 32), nn.GELU(approximate=mode), nn.Linear(32, 8)))
            for mode in ("tanh", "none")
        ]
        other = flow.blocks[1].mlp
        kernels.prepare_model(flow)
        self.assertIsInstance(flow.blocks[0].mlp, kernels.FlowMLP)
        self.assertIs(flow.blocks[1].mlp, other)
        source = SparseInput(torch.randn(4, 8), torch.zeros(4, 4, dtype=torch.int32))
        source.shape = (2, 8)
        original = Mock(return_value=source)
        self.assertIs(kernels.VertexAttention(original).eval()(source), source)
        original.assert_called_once_with(source, None)

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", kernels.linear)
    def test_flow_mlp_preserves_dense_and_sparse_hidden_rounding(self):
        layers = nn.Sequential(nn.Linear(64, 256), nn.GELU(approximate="tanh"), nn.Linear(256, 64))
        fused = kernels.FlowMLP(*layers).eval()
        x = torch.randn(3, 127, 64)
        self.assertTrue(torch.equal(fused(x), layers(x)))
        source = SparseInput(x[0], torch.zeros(127, 4, dtype=torch.int32))
        result = fused(source)
        self.assertIs(result.coords, source.coords)
        self.assertTrue(torch.equal(result.feats, layers(x[0])))
        # Other dtypes retain the explicit host casts.
        self.assertTrue(torch.equal(fused(x.half()), layers(x.half())))

    def test_single_mesh_modulation_broadcast_is_a_view_only_for_full_inference_batches(self):
        source = SparseInput(torch.randn(173, 64), torch.zeros(173, 4, dtype=torch.int32))
        source.layout = [slice(0, 173)]
        shift = torch.randn(1, 64)
        original = Mock()
        broadcast = kernels.single_mesh_broadcast(original)
        self.assertIs(broadcast(source, shift), original.return_value)
        with torch.no_grad():
            view = broadcast(source, shift)
            expected = torch.zeros_like(source.feats)
            expected[source.layout[0]] = shift[0]
            self.assertTrue(torch.equal(view, expected))
            self.assertEqual(view.stride(0), 0)
            self.assertEqual(view.data_ptr(), shift.data_ptr())
            self.assertIs(broadcast(source, shift.half()), original.return_value)
            source.layout = [slice(0, 172)]
            self.assertIs(broadcast(source, shift), original.return_value)
            source.shape = (2, 64)
            source.layout = [slice(0, 86), slice(86, 173)]
            self.assertIs(broadcast(source, shift.expand(2, -1)), original.return_value)

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", kernels.linear)
    def test_vertex_attention_matches_packed_host_transfers(self):
        heads, width, tokens = 4, 64, 173
        dim = heads * width
        x = torch.randn(tokens, dim)
        source = SparseInput(x, torch.randint(64, (tokens, 4)))
        context = torch.randn(1, 37, 64)
        layer = SimpleNamespace(
            num_heads=heads, channels=dim, to_out=nn.Linear(dim, dim),
            to_qkv=nn.Linear(dim, 3 * dim), to_q=nn.Linear(dim, dim), to_kv=nn.Linear(64, 2 * dim),
            rope=lambda q, k, coords: (q * 0.25, k * 0.5),
            q_rms_norm=F.normalize, k_rms_norm=F.normalize,
        )
        optimized = kernels.VertexAttention(layer).eval()
        for ctx in (None, context):
            if ctx is None:
                q, k, v = layer.to_qkv(x).reshape(tokens, 3, heads, width).unbind(1)
                q, k = layer.rope(q, k, source.coords[:, 1:])
                packed = torch.stack([layer.q_rms_norm(q), layer.k_rms_norm(k), v], dim=1)
                q, k, v = packed.unbind(1)
            else:
                q = layer.to_q(x).reshape(tokens, heads, width)
                k, v = layer.to_kv(ctx).reshape(-1, 2, heads, width).unbind(1)
            expected = layer.to_out(kernels.flash(q[None], k[None], v[None]).reshape(tokens, dim))
            result = optimized(source, ctx)
            self.assertIs(result.coords, source.coords)
            self.assertTrue(torch.equal(result.feats, expected))

    @torch.no_grad()
    def test_metal_vertex_heads_preserve_half_bits_and_refresh_spatial_phases(self):
        attention, source = vertex_heads_fixture()
        layer = attention.layer
        for step in range(4):
            if step == 2:
                source.coords[0, 1] += 1
            if step == 3:
                layer.rope.freqs[0] *= 0.5
            packed = torch.randn(173, 3, 12, 64).half()
            packed[-1, :, 0] = 0
            q, k, v = packed.float().unbind(1)
            q, k = layer.rope(q, k, source.coords[:, 1:])
            expected = (layer.q_rms_norm(q), layer.k_rms_norm(k), v)
            with patch.object(layer.rope, "_get_phases", wraps=layer.rope._get_phases) as phases:
                heads = attention._self_heads(source, kernels.array(packed))
                # First call also runs the reference; the next reuses the cached
                # phases, then only changes to coordinates or frequencies rebuild them.
                self.assertEqual(phases.call_count, [2, 0, 1, 1][step])
            self.assertTrue(attention._heads_verified)
            for result, ref in zip(heads, expected, strict=True):
                ref = ref.transpose(0, 1)[None].half().contiguous()
                self.assertTrue(torch.equal(kernels.tensor(result, torch.float16).view(torch.int16),
                                            ref.view(torch.int16)))

    @torch.no_grad()
    def test_vertex_heads_disable_unavailable_or_inexact_kernel(self):
        for fail in (True, False):
            attention, source = vertex_heads_fixture()
            packed = kernels.array(torch.randn(173, 3, 12, 64))
            with patch.object(kernels, "_metal_vertex_heads") as fused:
                if fail:
                    fused.side_effect = RuntimeError("kernel unavailable")
                else:
                    fused.return_value = [mx.zeros((1, 12, 173, 64), mx.float16)] * 3
                first = attention._self_heads(source, packed)
                second = attention._self_heads(source, packed)
                self.assertFalse(attention._heads_verified)
                fused.assert_called_once()
                for a, b in zip(first, second, strict=True):
                    self.assertTrue(mx.array_equal(a, b).item())
                    self.assertTrue(mx.any(a != 0).item())

    @torch.no_grad()
    def test_vertex_attention_reuses_only_matching_null_contexts(self):
        layer = SimpleNamespace(
            num_heads=2, channels=128, to_q=nn.Linear(128, 128),
            to_kv=nn.Linear(64, 256), to_out=nn.Linear(128, 128),
        )
        optimized = kernels.VertexAttention(layer).eval()
        context = torch.zeros(1, 1374, 64)
        source = SparseInput(torch.randn(173, 128), torch.randint(64, (173, 4)))
        changed = source.replace(torch.randn_like(source.feats))
        expected = kernels.VertexAttention(layer).eval()(changed, context).feats
        with patch.object(mx.fast, "scaled_dot_product_attention",
                          wraps=mx.fast.scaled_dot_product_attention) as attention:
            optimized(source, context).feats.zero_()
            reused = optimized(changed, context)
            self.assertTrue(torch.equal(reused.feats, expected))
            self.assertIs(reused.coords, source.coords)
            reused.feats.zero_()
            self.assertTrue(torch.equal(optimized(source, context).feats, expected))
            self.assertEqual(attention.call_count, 1)
            # The same context tensor can change in place between calls.
            context[0, -1, -1] = 1.0
            positive = optimized(source, context)
            self.assertEqual(attention.call_count, 2)
            self.assertFalse(torch.equal(positive.feats, expected))
            context.zero_()
            optimized(source, context[:, :-1])
            optimized(SparseInput(source.feats[:1], source.coords[:1]), context[:, :-1])
            self.assertEqual(attention.call_count, 4)

    @torch.no_grad()
    def test_sparse_1x1_matches_spconv_238_flat_weight_view(self):
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]])
        features = torch.tensor([[1., 0.], [2., -1.]])
        sparse = kernels.SparseConvTensor(features, coords, (1, 1, 2), 1)
        for channels in (2, 3):
            for bias in (False, True):
                with self.subTest(out_channels=channels, bias=bias):
                    layer = kernels.SubMConv3d(2, channels, 1, bias=bias)
                    layer.weight.flatten().copy_(torch.arange(2 * channels))
                    # spconv 2.3.8's non-int8 fast path with FILTER_HWIO=False.
                    expected = features @ layer.weight.view(2, channels)
                    if bias:
                        layer.bias.fill_(0.5)
                        expected += layer.bias
                    result = layer(sparse)
                    self.assertIs(result.indices, coords)
                    self.assertTrue(torch.equal(result.features, expected))

    @torch.no_grad()
    def test_sparse_3x3_krsc_weights_match_dense_cross_correlation(self):
        coords = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 1, 0]])
        features = torch.randn(5, 4)
        sparse = kernels.SparseConvTensor(features, coords, (2, 2, 2), 2)
        batch, depth, row, col = coords.T
        volume = torch.zeros((2, 4, 2, 2, 2))
        volume[batch, :, depth, row, col] = features
        layer = kernels.SubMConv3d(4, 8, 3)
        layer.weight.normal_(std=0.1)
        layer.bias.zero_()
        result = layer(sparse)
        dense = F.conv3d(volume, layer.weight.permute(0, 4, 1, 2, 3), padding=1)
        self.assertIs(result.indices, coords)
        torch.testing.assert_close(result.features, dense[batch, :, depth, row, col], atol=0.002, rtol=0.01)

    def test_solver_conditioning_produces_bounded_voxels_and_an_image(self):
        points = torch.tensor([[-0.2, -0.2, 0.05], [0.2, -0.2, 0.05], [0.0, 0.2, 0.05]])
        faces = torch.tensor([[0, 1, 2]])
        voxels, _, _ = mesh_voxels(points, faces, 16, [[-0.5] * 3, [0.5] * 3])
        self.assertGreater(len(voxels), 2)
        self.assertTrue((voxels[:, 2] == 8).all())
        renderer = WhiteModelRenderer(128, 1.2)
        images, _ = renderer.render(points.numpy(), faces.numpy(), 1, [45], [30])
        self.assertEqual(images[0].shape, (128, 128, 3))
        self.assertGreater(np.count_nonzero(images[0]), 100)


if __name__ == "__main__":
    unittest.main()
