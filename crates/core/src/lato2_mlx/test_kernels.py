import io
import sys
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import mlx.core as mx
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# The worker gets a copy of the shared fallback helper in its own directory.
sys.path.append(str(Path(__file__).resolve().parents[1]))
import mlx_fallback
import mlx_kernels as kernels
import mlx_patches as patches
import mlx_probes as probes
from mesh_conditioning import WhiteModelRenderer, mesh_voxels


class SparseInput:
    def __init__(self, features, coords):
        self.feats = features
        self.coords = coords
        self.shape = (1, features.shape[-1])
        self.layout = [slice(0, len(features))]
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
    return patches.VertexAttention(layer).eval(), source


class LayerNorm32(nn.LayerNorm):
    pass


class ModulatedSparseTransformerCrossBlock(nn.Module):
    """Single-mesh reference using the separate Torch residual updates."""
    share_mod = use_checkpoint = False

    def __init__(self, own, cross):
        super().__init__()
        self.self_attn, self.cross_attn = own, cross
        self.norm1 = LayerNorm32(768, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(768, eps=1e-6)
        self.norm3 = LayerNorm32(768, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(768, 6 * 768))
        self.mlp = nn.Module()
        self.mlp.mlp = nn.Sequential(nn.Linear(768, 64), nn.GELU(approximate="tanh"), nn.Linear(64, 768))

    def forward(self, source, mod, context):
        shift, scale, gate, shift2, scale2, gate2 = self.adaLN_modulation(mod).chunk(6, dim=1)
        x = source.feats
        h = self.norm1(x) * (1 + scale) + shift
        x = x + self.self_attn(source.replace(h)).feats * gate
        x = x + self.cross_attn(source.replace(self.norm2(x)), context).feats
        h = self.norm3(x) * (1 + scale2) + shift2
        return source.replace(x + self.mlp.mlp(h) * gate2)


def vertex_flow_fixture(*, full_blocks=False):
    class VertexSLatFlowModel:
        pass

    model = VertexSLatFlowModel()
    model.blocks = nn.ModuleList() if full_blocks else []
    for _ in range(2):
        attention, source = vertex_heads_fixture()
        own = attention.layer
        own.attn_mode, own.use_rope, own.qk_rms_norm = "full", True, True
        own.num_heads, own.channels = 12, 768
        own.to_qkv, own.to_out = nn.Linear(768, 2304), nn.Linear(768, 768)
        cross = nn.Module()
        cross.attn_mode, cross.qk_rms_norm = "full", False
        cross.num_heads, cross.channels = 12, 768
        cross.to_q = nn.Linear(768, 768)
        cross.to_kv = nn.Linear(1024 if full_blocks else 64, 1536)
        cross.to_out = nn.Linear(768, 768)
        if full_blocks:
            model.blocks.append(ModulatedSparseTransformerCrossBlock(own, cross))
        else:
            model.blocks.append(SimpleNamespace(self_attn=own, cross_attn=cross, mlp=SimpleNamespace(mlp=None)))
    patches.prepare_model(model)
    if full_blocks:
        return model.blocks[0].eval(), source
    return model.blocks, source


class RMSNorm(nn.Module):
    eps = 1e-5

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(64))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class RotaryPositionPhasesEmbedder:
    @staticmethod
    def apply_rotary_embedding(x, phases):
        pairs = torch.view_as_complex(x.unflatten(-1, (32, 2)))
        return torch.view_as_real(pairs * phases[:, None]).flatten(-2)


class TopologySiTBlockFlashVarlen(nn.Module):
    """Unpadded reference: return to Torch after each MLX linear and SDPA."""
    num_heads, head_dim, _n_adaln_chunks = 12, 64, 7
    with_cross_attn = True

    def __init__(self):
        super().__init__()
        self.norm1, self.norm_ca, self.norm2 = [nn.LayerNorm(768, elementwise_affine=False) for _ in range(3)]
        self.norm_q, self.norm_k, self.norm_q_ca, self.norm_k_ca = [RMSNorm() for _ in range(4)]
        self.qkv, self.kv_ca = nn.Linear(768, 2304), nn.Linear(768, 1536)
        self.q_ca, self.proj_out, self.proj_ca_out = [nn.Linear(768, 768) for _ in range(3)]
        self.adaLN_modulation = nn.Linear(768, 7 * 768)
        self.mlp = nn.Sequential(nn.Linear(768, 64), nn.GELU(approximate="tanh"), nn.Linear(64, 768))

    def forward(self, x, c, padding, phases, context, valid):
        def attend(q, k, v, mask):
            out = patches.attention(q, k, v, attn_mask=mask[:, None, None])
            return out.transpose(1, 2).reshape_as(x)

        rotate = RotaryPositionPhasesEmbedder.apply_rotary_embedding
        a, b, g, cross, d, e, f = self.adaLN_modulation(c).chunk(7, dim=1)
        h = self.norm1(x) * (1 + b[:, None]) + a[:, None]
        q, k, v = self.qkv(h).view(1, -1, 3, 12, 64).permute(2, 0, 3, 1, 4)
        q, k = rotate(self.norm_q(q), phases), rotate(self.norm_k(k), phases)
        x = x + g[:, None] * self.proj_out(attend(q, k, v, ~padding))
        q = self.q_ca(self.norm_ca(x)).view(1, -1, 12, 64).transpose(1, 2)
        k, v = self.kv_ca(context).view(1, -1, 2, 12, 64).permute(2, 0, 3, 1, 4)
        y = attend(self.norm_q_ca(q), self.norm_k_ca(k), v, valid)
        x = x + cross[:, None] * self.proj_ca_out(y)
        return x + f[:, None] * self.mlp(self.norm2(x) * (1 + e[:, None]) + d[:, None])


def topology_fixture(*, stack=False):
    class TopologySiTFlow:
        rope = RotaryPositionPhasesEmbedder()

    flow = TopologySiTFlow()
    flow.blocks = [TopologySiTBlockFlashVarlen()]
    if stack:
        flow.blocks = nn.ModuleList([*flow.blocks, TopologySiTBlockFlashVarlen()])
        for layer in flow.blocks:
            layer.norm1.eps = layer.norm_ca.eps = layer.norm2.eps = 1e-6
            layer.adaLN_modulation = nn.Sequential(nn.SiLU(), layer.adaLN_modulation)
    patches.prepare_model(flow)
    angles = torch.randn(1, 173, 32)
    args = [torch.randn(1, 173, 768), torch.randn(1, 768), torch.zeros(1, 173, dtype=torch.bool),
            torch.polar(torch.ones_like(angles), angles), torch.randn(1, 37, 768), torch.ones(1, 37, dtype=torch.bool)]
    return flow.blocks[0].eval(), args


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Silicon and Metal")
class MlxKernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        mx.set_default_device(mx.gpu)
        mlx_fallback._meshharbor_reported.clear()

    def assert_reports(self, log, kernel, reason):
        """One line, naming the kernel and why it is off."""
        self.assertEqual(log.getvalue(), f"MeshHarbor: {kernel} disabled, using the slower reference path: {reason}\n")

    def test_probe_reports_real_compiler_and_dispatch_failures_once(self):
        def run(source, threads):
            kernel = mx.fast.metal_kernel(name=f"meshharbor_probe_{threads}", input_names=["a"],
                                          output_names=["b"], source=source)
            result, = kernel(inputs=[mx.ones(4)], grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
                             output_shapes=[(4,)], output_dtypes=[mx.float32])
            return mx.any(result).item()

        # MLX rejects a threadgroup above the device limit with ValueError.
        for error, source, threads, detail in ((RuntimeError, "b[0] = missing;", 1, "undeclared identifier 'missing'"),
                                               (ValueError, "b[0] = a[0];", 1 << 16, "maximum allowed threads")):
            with self.subTest(error=error.__name__):
                with self.assertRaises(error):
                    run(source, threads)
                with redirect_stderr(io.StringIO()) as log:
                    for _ in range(2):
                        result = mlx_fallback._meshharbor_probe("test kernel", lambda: run(source, threads))
                        self.assertIs(result, False)
                self.assertEqual(log.getvalue().count("\n"), 1)
                self.assertIn("test kernel disabled", log.getvalue())
                self.assertIn(detail, log.getvalue())
        with redirect_stderr(io.StringIO()) as log, self.assertRaises(KeyError):
            mlx_fallback._meshharbor_probe("test kernel", lambda: {}["a bug, not a Metal failure"])
        self.assertEqual(log.getvalue(), "")

    def test_linear_and_volume_convolutions(self):
        pairs = [
            (patches.linear, nn.Linear(8, 5), torch.randn(3, 7, 8)),
            (patches.conv3d, nn.Conv3d(4, 8, 3, padding=1, stride=2), torch.randn(1, 4, 8, 6, 7)),
            (patches.conv_transpose3d, nn.ConvTranspose3d(4, 8, 3, padding=1, stride=2, output_padding=1),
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
            patches.attention(tensor, tensor, tensor, mask),
            F.scaled_dot_product_attention(tensor, tensor, tensor, mask),
            atol=0.002, rtol=0.01,
        )
        packed = tensor.transpose(1, 2).reshape(14, 3, 16)
        offsets = torch.tensor([0, 7, 14])
        output = patches.flash_varlen(packed, packed, packed, offsets, offsets, 7, 7)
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
            actual = mx.take(kernels.gelu_table(mode), kernels.array(finite).view(mx.uint16))
            self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_metal_bias_gelu_preserves_half_bits_and_broadcasts_across_rows(self):
        self.assertIsNotNone(probes.bias_gelu_kernel())
        bits = np.arange(65536, dtype=np.uint16)
        for width, mode in ((3072, "tanh"), (256, "none")):
            table = kernels.gelu_table(mode)
            hidden = mx.array(np.tile(bits, 3).view(np.float16).reshape(1, -1, width))
            bias = kernels.array(torch.randn(width))
            expected = mx.take(table, (hidden + bias).view(mx.uint16))
            with patch.object(kernels, "metal_bias_gelu", wraps=kernels.metal_bias_gelu) as fused:
                actual = patches._bias_gelu(hidden, bias, table)
                fused.assert_called_once()
            self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_bias_gelu_falls_back_after_failed_kernel_probe(self):
        self.addCleanup(probes.bias_gelu_kernel.cache_clear)
        table = kernels.gelu_table("tanh")
        hidden, bias = kernels.array(torch.randn(17, 3072)), kernels.array(torch.randn(3072))
        expected = mx.take(table, (hidden + bias).view(mx.uint16))
        for fail in (RuntimeError, ValueError, None):
            probes.bias_gelu_kernel.cache_clear()
            mlx_fallback._meshharbor_reported.clear()
            with patch.object(kernels, "metal_bias_gelu") as fused, redirect_stderr(io.StringIO()) as log:
                if fail:
                    fused.side_effect = fail("kernel unavailable")
                else:
                    fused.side_effect = lambda kernel, x, b, lut: mx.zeros_like(x)
                for _ in range(2):
                    actual = patches._bias_gelu(hidden, bias, table)
                    self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
                fused.assert_called_once()
            self.assert_reports(log, "LATO.2 bias and GELU kernel",
                                "kernel unavailable" if fail else "its output differs from the reference")

    def test_bias_gelu_skips_unreviewed_widths_empty_inputs_and_missing_bias(self):
        table = kernels.gelu_table("tanh")
        with patch.object(probes, "bias_gelu_kernel") as probe:
            for shape, bias in (((5, 257), mx.ones(257, mx.float16)), ((0, 256), mx.ones(256, mx.float16)),
                                ((3, 3072), None)):
                hidden = kernels.array(torch.randn(*shape))
                expected = mx.take(table, (hidden if bias is None else hidden + bias).view(mx.uint16))
                actual = patches._bias_gelu(hidden, bias, table)
                self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
            probe.assert_not_called()

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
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
        patches.prepare_model(model)
        optimized = model.eval().connection_predictor
        self.assertIsInstance(optimized, patches.TopologyConnections)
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
        patches.prepare_model(model)
        self.assertIs(model.connection_predictor, other)

    @torch.no_grad()
    def test_topology_scores_beyond_half_precision_are_rejected_not_dropped(self):
        predictor = nn.Module()
        predictor.mlp = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 1))
        connections = patches.TopologyConnections(predictor).eval()
        u, v = torch.randn(1, 137, 2, 64).unbind(2)
        with patch.object(patches.TopologyConnections, "forward",
                          patches._checked_stage(patches.TopologyConnections.forward, "topology decoder")):
            self.assertEqual(connections(u, v).shape, (1, 137))
            u[0, 5, 0] = 70000.0  # Finite in FP32. Unchecked, the pair would only miss the edge threshold.
            with self.assertRaisesRegex(RuntimeError, "LATO.2 topology decoder produced NaN or infinite"):
                connections(u, v)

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
        patches.prepare_model(flow)
        self.assertIsInstance(flow.blocks[0].mlp, patches.FlowMLP)
        self.assertIs(flow.blocks[1].mlp, other)
        source = SparseInput(torch.randn(4, 8), torch.zeros(4, 4, dtype=torch.int32))
        source.shape = (2, 8)
        original = Mock(return_value=source)
        self.assertIs(patches.VertexAttention(original).eval()(source), source)
        original.assert_called_once_with(source, None)

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_flow_mlp_preserves_dense_and_sparse_hidden_rounding(self):
        layers = nn.Sequential(nn.Linear(64, 256), nn.GELU(approximate="tanh"), nn.Linear(256, 64))
        fused = patches.FlowMLP(*layers).eval()
        x = torch.randn(3, 127, 64)
        self.assertTrue(torch.equal(fused(x), layers(x)))
        source = SparseInput(x[0], torch.zeros(127, 4, dtype=torch.int32))
        result = fused(source)
        self.assertIs(result.coords, source.coords)
        self.assertTrue(torch.equal(result.feats, layers(x[0])))
        # Other dtypes retain the explicit host casts.
        self.assertTrue(torch.equal(fused(x.half()), layers(x.half())))

    def test_flow_residual_preserves_half_bias_and_fp32_addition_order(self):
        raw = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.float16))
        # All finite half values, including signed zeros, subnormals and ties.
        raw = raw[torch.isfinite(raw)].reshape(-1, 256)
        bias = torch.tensor([2 ** -11, -(2 ** -11), -0., 2 ** -24], dtype=torch.float16).repeat(64)
        x = torch.randn(raw.shape)
        gate = torch.randn(256).half().float()
        offset = torch.randn(256).half().float()
        for b, g, row in ((bias, gate, None), (bias, None, None), (bias, gate, offset),
                          (None, gate, None), (None, None, None)):
            product = kernels.array(raw)
            projected = product if b is None else product + kernels.array(b)
            update = kernels.tensor(projected, torch.float32)
            expected = x + (update if g is None else update * g)
            if row is not None:
                expected = expected + row
            actual = kernels.flow_residual(
                kernels.array(x, mx.float32), (product, None if b is None else kernels.array(b)),
                None if g is None else kernels.array(g, mx.float32),
                None if row is None else kernels.array(row, mx.float32),
            )
            self.assertEqual(actual.dtype, mx.float32)
            self.assertTrue(torch.equal(kernels.tensor(actual, torch.float32).view(torch.int32),
                                        expected.view(torch.int32)))

    @torch.no_grad()
    def test_gated_mlp_matches_separate_projections_with_and_without_output_bias(self):
        for has_bias in (True, False):
            layers = nn.Sequential(nn.Linear(768, 3072), nn.GELU(approximate="tanh"),
                                   nn.Linear(3072, 768, bias=has_bias))
            x, gate = torch.randn(73, 768), torch.randn(768).half().float()
            with patch.object(nn.Linear, "forward", patches.linear):
                expected = x + layers(x) * gate
            parts = patches._mlp_parts(layers, kernels.array(x))
            self.assertEqual(parts[1] is not None, has_bias)
            result = kernels.flow_residual(kernels.array(x, mx.float32), parts, kernels.array(gate, mx.float32))
            self.assertTrue(torch.equal(kernels.tensor(result, torch.float32).view(torch.int32),
                                        expected.view(torch.int32)))

    def test_single_mesh_modulation_broadcast_is_a_view_only_for_full_inference_batches(self):
        source = SparseInput(torch.randn(173, 64), torch.zeros(173, 4, dtype=torch.int32))
        source.layout = [slice(0, 173)]
        shift = torch.randn(1, 64)
        original = Mock()
        broadcast = patches.single_mesh_broadcast(original)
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
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_topology_block_preserves_host_rounding_and_refreshes_conditioning(self):
        block, args = topology_fixture()
        self.assertIsInstance(block, patches.TopologyBlock)
        layer = block.layer
        for step in range(4):
            args[0].normal_()
            args[1].normal_()
            args[3] = args[3].roll(1, dims=1)
            if step == 1:
                args[4] = args[4].clone()
            if step == 2:
                args[4][0, 0].neg_()
            expected = layer(*args)
            with patch.object(layer.kv_ca, "forward", wraps=layer.kv_ca.forward) as kv:
                actual = block(*args)
                self.assertEqual(kv.call_count, [1, 0, 1, 0][step])
            self.assertTrue(block._heads_verified)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

    @torch.no_grad()
    def test_topology_cache_is_per_layer_and_invalidates_all_entries(self):
        cache = patches.FlowKVCache(patches._topology_kv)
        layers = [nn.Module(), nn.Module()]
        for layer in layers:
            layer.kv_ca = nn.Linear(768, 1536)
            layer.norm_k_ca = RMSNorm()
        context = torch.zeros(1, 17, 768)
        a, b = [cache.keys_values(layer, context) for layer in layers]
        self.assertIsNot(a, b)
        self.assertIs(cache.keys_values(layers[0], context.clone()), a)
        context[0, 0, 0] = -0.0
        self.assertIsNot(cache.keys_values(layers[0], context), a)
        self.assertIsNot(cache.keys_values(layers[1], context), b)
        shorter = cache.keys_values(layers[1], context[:, :5])
        self.assertEqual(shorter[0].shape, (1, 12, 5, 64))

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_topology_block_falls_back_if_either_head_check_fails(self):
        fused = kernels.metal_topology_heads
        for fail_self in (RuntimeError, ValueError, None):
            block, args = topology_fixture()
            mlx_fallback._meshharbor_reported.clear()

            def faulty(packed, norms, phases):
                if fail_self:
                    raise fail_self("kernel unavailable")
                if phases is None:
                    return (mx.zeros((1, 12, 173, 64), mx.float16),)
                return fused(packed, norms, phases)

            expected = block.layer(*args)
            with (patch.object(kernels, "metal_topology_heads", side_effect=faulty) as heads,
                  redirect_stderr(io.StringIO()) as log):
                self.assertTrue(torch.equal(block(*args), expected))
                self.assertFalse(block._heads_verified)
                self.assertTrue(torch.equal(block(*args), expected))
                self.assertEqual(heads.call_count, 1 if fail_self else 2)
            self.assert_reports(log, "LATO.2 topology attention heads kernel",
                                "kernel unavailable" if fail_self else "its output differs from the reference")

    def test_topology_block_delegates_unreviewed_layouts_and_masks(self):
        block, args = topology_fixture()
        with patch.object(block.layer, "forward") as original:
            self.assertIs(block(*args), original.return_value)  # gradients enabled
            with torch.no_grad():
                for index, value in ((0, args[0].half()), (0, args[0].expand(2, -1, -1)),
                                     (2, ~args[2]), (3, args[3][..., :-1]), (4, None), (5, ~args[5])):
                    changed = args.copy()
                    changed[index] = value
                    self.assertIs(block(*changed), original.return_value)
                self.assertIs(block.train()(*args), original.return_value)
        self.assertIsNone(block._heads_verified)
        block.layer.norm_q.eps = 1e-6
        self.assertFalse(patches._matches_topology_block(block.layer))

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_topology_stack_matches_masked_blocks_and_rechecks_lengths(self):
        stack, args = topology_fixture(stack=True)
        self.assertIsInstance(stack, patches.TopologyFlowStack)
        reference = deepcopy(stack.blocks)
        for step in range(5):
            args[0].normal_()
            args[1].normal_()
            args[3] = args[3].roll(1, dims=1)
            if step == 2:
                args[4][0, 0].neg_()
            if step == 3:
                args[4], args[5] = args[4][:, :-1], args[5][:, :-1]
            if step == 4:
                for index in (0, 2, 3):
                    args[index] = args[index][:, :-1]
            expected = args[0]
            for block in reference:
                expected = block(expected, *args[1:])
            with (patch.object(mx.fast, "scaled_dot_product_attention",
                               wraps=mx.fast.scaled_dot_product_attention) as sdpa,
                  patch.object(kernels, "tensor", wraps=kernels.tensor) as readback):
                actual = stack(*args)
                masked = [call.kwargs["mask"] is not None for call in sdpa.call_args_list]
                # Each new length pair runs the masked reference before the trial.
                self.assertEqual(masked, ([True] * 4 if step in (0, 3, 4) else []) + [False] * 4)
                if step == 1:
                    readback.assert_called_once()
            self.assertFalse(stack._disabled)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_topology_stack_never_reuses_mask_eligibility(self):
        stack, args = topology_fixture(stack=True)
        stack(*args)
        self.assertIsNotNone(stack._verified_shape)
        with (patch.object(stack, "_metal") as fused,
              patch.object(stack.blocks[0].layer, "forward", return_value=args[0]) as original,
              patch.object(stack.blocks[1].layer, "forward", return_value=args[0])):
            for index in (2, 5):
                args[index][0, -1].logical_not_()
                stack(*args)
                original.assert_called_once_with(*args)
                original.reset_mock()
                args[index][0, -1].logical_not_()
            with torch.enable_grad():
                stack(*args)
            stack.train()(*args)
            self.assertEqual(original.call_count, 2)
            fused.assert_not_called()
        block = stack.blocks[0]
        block.layer.norm_ca.eps = 1e-5
        self.assertFalse(patches._matches_topology_stack_block(block))

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_topology_stack_keeps_masked_path_after_failed_probe(self):
        for failure in ("mismatch", RuntimeError, ValueError, "heads"):
            stack, args = topology_fixture(stack=True)
            mlx_fallback._meshharbor_reported.clear()
            expected = args[0]
            for block in stack.blocks:
                expected = block.layer(expected, *args[1:])
            with (patch.object(stack, "_metal", return_value=torch.zeros_like(expected)) as fused,
                  patch.object(probes, "verify_heads", return_value=failure != "heads"),
                  redirect_stderr(io.StringIO()) as log):
                if isinstance(failure, type):
                    fused.side_effect = failure("kernel unavailable")
                for _ in range(2):
                    actual = stack(*args)
                    self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
                    self.assertTrue(stack._disabled)
                self.assertEqual(fused.call_count, 0 if failure == "heads" else 1)
            if failure == "heads":
                self.assertEqual(log.getvalue(), "")  # verify_heads reports its own kernel.
            else:
                self.assert_reports(log, "LATO.2 topology flow stack",
                                    "its output differs from the reference" if failure == "mismatch"
                                    else "kernel unavailable")

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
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
        optimized = patches.VertexAttention(layer).eval()
        for ctx in (None, context):
            if ctx is None:
                q, k, v = layer.to_qkv(x).reshape(tokens, 3, heads, width).unbind(1)
                q, k = layer.rope(q, k, source.coords[:, 1:])
                packed = torch.stack([layer.q_rms_norm(q), layer.k_rms_norm(k), v], dim=1)
                q, k, v = packed.unbind(1)
            else:
                q = layer.to_q(x).reshape(tokens, heads, width)
                k, v = layer.to_kv(ctx).reshape(-1, 2, heads, width).unbind(1)
            expected = layer.to_out(patches.flash(q[None], k[None], v[None]).reshape(tokens, dim))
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
    def test_vertex_heads_apply_bias_after_rounding_and_before_rotation(self):
        attention, source = vertex_heads_fixture()
        reference = patches.VertexAttention(attention.layer).eval()
        reference._heads_verified = False
        bias = torch.randn(3, 12, 64).half()
        packed = torch.randn(173, 3, 12, 64).half()
        # Cover ties, signed zero and small values in the unrotated V head.
        bias[2, 0, :4] = torch.tensor([2 ** -11, 2 ** -11, -0., 2 ** -24])
        packed[:, 2, 0, :4] = torch.tensor([1., 1. + 2 ** -10, -0., 0.])
        for _ in range(2):
            raw = kernels.array(packed)
            expected = reference._self_heads(source, raw + kernels.array(bias))
            actual = attention._self_heads(source, raw, kernels.array(bias.flatten()))
            self.assertTrue(attention._heads_verified)
            for head, ref in zip(actual, expected, strict=True):
                self.assertTrue(mx.array_equal(head.view(mx.uint16), ref.view(mx.uint16)).item())
            packed[:, :2].normal_()

    @torch.no_grad()
    def test_vertex_heads_disable_unavailable_or_inexact_kernel(self):
        for fail in (RuntimeError, ValueError, None):
            attention, source = vertex_heads_fixture()
            mlx_fallback._meshharbor_reported.clear()
            packed = kernels.array(torch.randn(173, 3, 12, 64))
            with patch.object(kernels, "metal_vertex_heads") as fused, redirect_stderr(io.StringIO()) as log:
                if fail:
                    fused.side_effect = fail("kernel unavailable")
                else:
                    fused.return_value = [mx.zeros((1, 12, 173, 64), mx.float16)] * 3
                first = attention._self_heads(source, packed)
                second = attention._self_heads(source, packed)
                self.assertFalse(attention._heads_verified)
                fused.assert_called_once()
                for a, b in zip(first, second, strict=True):
                    self.assertTrue(mx.array_equal(a, b).item())
                    self.assertTrue(mx.any(a != 0).item())
            self.assert_reports(log, "LATO.2 vertex attention heads kernel",
                                "kernel unavailable" if fail else "its output differs from the reference")

    @torch.no_grad()
    def test_flow_norm_matches_host_affine_and_modulation_bits(self):
        weight, bias = torch.randn(768), torch.randn(768)
        for x in (torch.ones(1, 768), torch.randn(173, 768), torch.randn(257, 768) * 1e-5,
                  torch.randn(35, 768) + 100):
            plain = kernels.flow_norm(kernels.array(x, mx.float32))
            ref = kernels.array(F.layer_norm(x, (768,), eps=1e-6))
            self.assertTrue(mx.array_equal(plain.view(mx.uint16), ref.view(mx.uint16)).item())
            for learned in (False, True):
                if learned:
                    expected = F.layer_norm(x, (768,), weight, bias, eps=1e-6)
                else:
                    expected = F.layer_norm(x, (768,), eps=1e-6) * weight + bias
                inputs = [kernels.array(t, mx.float32) for t in (x, weight, bias)]
                actual = kernels.flow_norm(*inputs)
                self.assertEqual(actual.dtype, mx.float16)
                self.assertTrue(mx.array_equal(actual.view(mx.uint16), kernels.array(expected).view(mx.uint16)).item())

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_vertex_stack_matches_separate_blocks_with_one_warm_readback(self):
        stack, source = vertex_flow_fixture(full_blocks=True)
        self.assertIsInstance(stack, patches.VertexFlowStack)
        reference = deepcopy(stack.blocks)
        mod, context = torch.randn(1, 768), torch.randn(1, 37, 1024)
        for step in range(2):
            if step:
                mod.normal_()
                source.feats.normal_()
                source.coords[0, 1] += 1
                context[0, 0].neg_()
            for branch in (context, torch.zeros_like(context)):
                expected = source
                for block in reference:
                    expected = block(expected, mod, branch)
                with patch.object(kernels, "tensor", wraps=kernels.tensor) as readback:
                    actual = stack(source, mod, branch)
                    if step:
                        readback.assert_called_once()
                self.assertTrue(stack._verified)
                self.assertIs(actual.coords, source.coords)
                self.assertTrue(torch.equal(actual.feats.view(torch.int32), expected.feats.view(torch.int32)))
                actual.feats.zero_()

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_vertex_stack_scopes_buffer_cache_to_verified_blocks(self):
        stack, source = vertex_flow_fixture(full_blocks=True)
        mod, context = torch.randn(1, 768), torch.randn(1, 37, 1024)
        previous = 96 * 1024**2
        original = mx.set_cache_limit(previous)
        self.addCleanup(mx.set_cache_limit, original)
        scoped = [call(512 * 1024**2), call(previous)]
        with patch.object(mx, "set_cache_limit", wraps=mx.set_cache_limit) as limit:
            stack(source, mod, context)
            self.assertTrue(stack._verified)
            self.assertEqual(limit.call_args_list, scoped)
            limit.reset_mock()
            with patch.object(patches, "_vertex_block", side_effect=RuntimeError("block failed")):
                with self.assertRaisesRegex(RuntimeError, "block failed"):
                    stack(source, mod, context)
            self.assertEqual(limit.call_args_list, scoped)
            limit.reset_mock()
            stack._verified = False
            stack(source, mod, context)
            limit.assert_not_called()
        self.assertEqual(mx.set_cache_limit(previous), previous)

    @torch.no_grad()
    @patch.object(nn.Linear, "forward", patches.linear)
    def test_vertex_stack_disables_failed_or_inexact_transforms(self):
        for fail in (RuntimeError, ValueError, None):
            stack, source = vertex_flow_fixture(full_blocks=True)
            mlx_fallback._meshharbor_reported.clear()
            mod, context = torch.randn(1, 768), torch.randn(1, 37, 1024)
            expected = source
            for block in stack.blocks:
                expected = block(expected, mod, context)
            with (patch.object(kernels, "flow_norm") as norm, patch.object(patches, "_vertex_block") as fused,
                  redirect_stderr(io.StringIO()) as log):
                if fail:
                    norm.side_effect = fail("kernel unavailable")
                else:
                    norm.return_value = mx.zeros(source.feats.shape, mx.float16)
                for _ in range(2):
                    actual = stack(source, mod, context)
                    self.assertIs(stack._verified, False)
                    self.assertTrue(torch.equal(actual.feats.view(torch.int32), expected.feats.view(torch.int32)))
                self.assertEqual(norm.call_count, 1 if fail else 2)
                fused.assert_not_called()
            self.assert_reports(log, "LATO.2 vertex flow stack",
                                "kernel unavailable" if fail else "its output differs from the reference")

    def test_vertex_stack_rejects_other_layouts_and_non_inference_calls(self):
        stack, source = vertex_flow_fixture(full_blocks=True)
        first, second = stack.blocks
        for obj, name, value in ((first, "share_mod", True), (first.norm1, "eps", 1e-5),
                                 (first.norm2, "bias", None), (first.adaLN_modulation[0], "inplace", True)):
            with patch.object(obj, name, value):
                self.assertFalse(patches._matches_vertex_block(first))
        mod, context = torch.randn(1, 768), torch.randn(1, 37, 1024)
        with (patch.object(first, "forward", return_value=source) as one,
              patch.object(second, "forward", return_value=source) as two,
              patch.object(probes, "verify_vertex_transforms") as probe):
            stack(source, mod, context)  # gradients enabled
            with torch.no_grad():
                stack.train()(source, mod, context)
                stack.eval()(source, mod.half(), context)
                stack(source, mod, context[:, :0])
                stack(source, mod, context.expand(2, -1, -1))
                source.layout = [slice(0, len(source.feats) - 1)]
                stack(source, mod, context)
            probe.assert_not_called()
            self.assertEqual(one.call_count, 6)
            self.assertEqual(two.call_count, 6)

    @torch.no_grad()
    def test_guidance_reuses_only_the_first_self_attention_and_returns_fresh_storage(self):
        blocks, source = vertex_flow_fixture()
        first, second = [b.self_attn.eval() for b in blocks]
        expected = patches.VertexAttention(first.layer).eval()(source).feats
        other = SparseInput(source.feats.clone(), source.coords.clone())
        with patch.object(mx.fast, "scaled_dot_product_attention",
                          wraps=mx.fast.scaled_dot_product_attention) as attention:
            first(source).feats.zero_()
            reused = first(other)
            self.assertIs(reused.coords, other.coords)
            self.assertTrue(torch.equal(reused.feats.view(torch.int32), expected.view(torch.int32)))
            self.assertEqual(attention.call_count, 1)
            first(other)  # The hit consumed the entry.
            self.assertEqual(attention.call_count, 2)
            second(source)
            second(other)
            self.assertEqual(attention.call_count, 4)

    @torch.no_grad()
    def test_guidance_rechecks_projection_and_rotary_inputs_after_in_place_changes(self):
        blocks, source = vertex_flow_fixture()
        first = blocks[0].self_attn.eval()
        reference = patches.VertexAttention(first.layer).eval()
        source.feats[0, 0] = 0.0
        first(source)
        for value, index, replacement in ((source.feats, (0, 0), -0.0), (source.feats, (1, 2), 7.0),
                                          (source.coords, (0, 1), 128), (first.layer.rope.freqs, 0, 0.5)):
            value[index] = replacement
            expected = reference(source).feats
            with patch.object(mx.fast, "scaled_dot_product_attention",
                              wraps=mx.fast.scaled_dot_product_attention) as attention:
                actual = first(source)
                self.assertEqual(attention.call_count, 1)
            self.assertTrue(torch.equal(actual.feats.view(torch.int32), expected.view(torch.int32)))

    @torch.no_grad()
    def test_vertex_conditioning_survives_null_branch_but_not_context_edits(self):
        blocks, source = vertex_flow_fixture()
        cross = blocks[0].cross_attn.eval()
        reference = patches.VertexAttention(cross.layer).eval()
        context = torch.randn(1, 37, 64)
        null = torch.zeros_like(context)
        for step, (ctx, kv_calls) in enumerate(((context, 1), (null, 1), (context.clone(), 0),
                                                (null, 0), (context, 1), (context[:, :-1], 1))):
            if step == 4:
                context[0, 0].neg_()
            source.feats.normal_()
            expected = reference(source, ctx).feats
            with patch.object(kernels, "project", wraps=kernels.project) as project:
                actual = cross(source, ctx).feats
            self.assertEqual(sum(call.args[0] is cross.layer.to_kv for call in project.call_args_list), kv_calls)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

    @torch.no_grad()
    def test_vertex_attention_reuses_only_matching_null_contexts(self):
        layer = SimpleNamespace(
            num_heads=2, channels=128, to_q=nn.Linear(128, 128),
            to_kv=nn.Linear(64, 256), to_out=nn.Linear(128, 128),
        )
        optimized = patches.VertexAttention(layer).eval()
        context = torch.zeros(1, 1374, 64)
        source = SparseInput(torch.randn(173, 128), torch.randint(64, (173, 4)))
        changed = source.replace(torch.randn_like(source.feats))
        expected = patches.VertexAttention(layer).eval()(changed, context).feats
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
        sparse = patches.SparseConvTensor(features, coords, (1, 1, 2), 1)
        for channels in (2, 3):
            for bias in (False, True):
                with self.subTest(out_channels=channels, bias=bias):
                    layer = patches.SubMConv3d(2, channels, 1, bias=bias)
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
        sparse = patches.SparseConvTensor(features, coords, (2, 2, 2), 2)
        batch, depth, row, col = coords.T
        volume = torch.zeros((2, 4, 2, 2, 2))
        volume[batch, :, depth, row, col] = features
        layer = patches.SubMConv3d(4, 8, 3)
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
