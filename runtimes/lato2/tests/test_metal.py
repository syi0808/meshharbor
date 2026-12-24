"""The Metal layers and kernels against PyTorch, and their fallbacks."""

import io
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from unittest.mock import call, patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import support
from lato2 import checkpoints, models
from lato2.errors import Rejected, check_finite
from lato2.layers import DotProductAttention, SparseTensor, rotary_phases, rotate
from lato2.models.topology import ConnectionPredictor
from lato2.sparse_conv import SparseConv3d

if support.HAS_MLX:
    import mlx.core as mx

    from lato2 import mlx_backend
    from lato2.mlx_backend import fallback, kernels, layers, probes, topology_flow, vertex_flow

METAL = support.HAS_MLX and mx.metal.is_available()


def bits(tensor):
    return tensor.view(torch.int32 if tensor.dtype == torch.float32 else torch.int16)


def same_bits(a, b):
    return a.dtype == b.dtype and mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


@unittest.skipUnless(support.HAS_MLX, support.NEEDS_MLX)
@unittest.skipUnless(METAL, "Metal is not available")
class MetalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        mlx_backend.prepare()
        fallback._reported.clear()
        inference = torch.inference_mode()
        inference.__enter__()
        self.addCleanup(inference.__exit__, None, None, None)

    def assert_same(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(bits(actual), bits(expected)))

    def assert_reports(self, log, kernel, reason):
        """One line, naming the kernel and why it is off."""
        self.assertEqual(log.getvalue(), f"MeshHarbor: {kernel} disabled, using the slower reference path: {reason}\n")


class Fallback(MetalTests):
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
                        self.assertIs(fallback.probe("test kernel", lambda: run(source, threads)), False)
                self.assertEqual(log.getvalue().count("\n"), 1)
                self.assertIn("test kernel disabled", log.getvalue())
                self.assertIn(detail, log.getvalue())
        with redirect_stderr(io.StringIO()) as log, self.assertRaises(KeyError):
            fallback.probe("test kernel", lambda: {}["a bug, not a Metal failure"])
        self.assertEqual(log.getvalue(), "")


class Layers(MetalTests):
    def test_layers_match_pytorch(self):
        for layer, inputs in (
            (nn.Linear(8, 5), [torch.randn(3, 7, 8)]),
            (nn.Conv3d(4, 8, 3, padding=1, stride=2), [torch.randn(1, 4, 8, 6, 7)]),
            (nn.Conv3d(4, 8, 3, padding=2, dilation=2, bias=False), [torch.randn(1, 4, 8, 6, 7)]),
            (DotProductAttention(), [torch.randn(2, 3, tokens, 16) for tokens in (7, 5, 5)]),
        ):
            expected = layer(*inputs)
            actual = mlx_backend.convert(layer)(*inputs)
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
        for options in (dict(padding_mode="reflect"), dict(groups=2)):
            with self.assertRaisesRegex(ValueError, "Conv3d"):
                mlx_backend.convert(nn.Conv3d(4, 8, 3, padding=1, **options))

    def test_sparse_convolutions_match_pytorch(self):
        cells = torch.from_numpy(np.argwhere(np.random.default_rng(1).random((9, 9, 9)) < 0.2))
        for kernel_size, limit in ((1, 8_000_000), (3, 8_000_000), (3, 1000)):
            layer = SparseConv3d(6, 5, kernel_size).requires_grad_(False)
            layer.conv.weight.normal_(std=0.2)
            layer.conv.bias.normal_()
            x = SparseTensor(torch.randn(len(cells), 6), cells)
            expected = layer(x)
            with patch.object(layers, "SPARSE_STEP_VALUES", limit):
                actual = mlx_backend.convert(layer)(x)
            self.assertIs(actual.coords, cells)
            torch.testing.assert_close(actual.feats, expected.feats, rtol=0.01, atol=0.002)

    def test_strided_projection_import_and_independent_torch_storage(self):
        packed = torch.randn(2, 257, 3, 4, 32)
        view = packed[:, :, 1].transpose(1, 2)
        actual = kernels.array(view)
        expected = mx.array(view.numpy(), dtype=mx.float16)
        self.assertTrue(same_bits(actual, expected))
        for dtype in (torch.float16, torch.float32):
            result = kernels.tensor(actual, dtype)
            self.assertTrue(torch.equal(result, view.half().to(dtype)))
            result.zero_()
            self.assertTrue(mx.array_equal(actual, expected).item())

    def test_only_known_layers_are_replaced(self):
        class Subclass(nn.Linear):
            pass

        model = nn.ModuleDict({
            "linear": nn.Linear(4, 4), "subclass": Subclass(4, 4), "norm": nn.LayerNorm(4),
            "mlp": nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4)),
            "other": nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4)),
        })
        mlx_backend.convert(model)
        self.assertEqual([type(model[name]).__name__ for name in model],
                         ["MetalLinear", "Subclass", "LayerNorm", "MetalMlp", "Sequential"])
        self.assertIsInstance(model["other"][0], layers.MetalLinear)

    def test_every_model_matches_pytorch_with_a_small_configuration(self):
        cells = torch.from_numpy(np.argwhere(np.random.default_rng(1).random((8, 8, 8)) < 0.1))
        count, cond = len(cells), torch.randn(9, support.COND)
        vertices = torch.randint(16, (30, 3))
        cases = {
            "structure_flow": lambda model: model(torch.ones(1, 8, 2, 2, 2), 432.0, cond),
            "structure_decoder": lambda model: model(torch.linspace(-1, 1, 64).view(1, 8, 2, 2, 2)),
            "vertex_flow": lambda model: model(torch.ones(count, 8), 432.0, cond, cells, 200.0),
            "offset_head": lambda model: model(torch.ones(5, 32)),
            "topology_flow": lambda model: model(torch.ones(30, 8), 0.42, vertices, torch.ones(7, 24)),
            "voxel_encoder": lambda model: model(cells, 8),
        }
        for name, run in cases.items():
            with self.subTest(model=name):
                model = support.build(name)
                expected = run(model)
                actual = run(mlx_backend.convert(model))
                self.assertGreater(expected.std(), 0.01)
                torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.01)

    def test_decoders_match_pytorch_with_a_small_configuration(self):
        cells = torch.from_numpy(np.argwhere(np.random.default_rng(1).random((8, 8, 8)) < 0.1))
        latent = SparseTensor(torch.randn(len(cells), 8), cells)
        model = support.build("vertex_decoder")
        # Keep every cell and child. Scores close to the threshold can fall on either side of it.
        for head in (model.vtx_pruning_head, model.decoder_vtx[0].upsample.pruning_head):
            head.mlp[2].bias.fill_(20.0)
        expected = model(latent, 0.5)
        actual = mlx_backend.convert(model)(latent, 0.5)
        self.assertTrue(torch.equal(actual.coords, expected.coords))
        self.assertEqual(len(expected.coords), 8 * len(cells))
        torch.testing.assert_close(actual.feats, expected.feats, rtol=0.02, atol=0.02)
        vertices, z = torch.randint(16, (30, 3)), torch.randn(30, 8)
        model = support.build("topology_decoder")
        scores = []
        model.connection_predictor.register_forward_hook(lambda module, inputs, output: scores.append(output))
        model(z, vertices)
        model = mlx_backend.convert(model)
        model.connection_predictor.register_forward_hook(lambda module, inputs, output: scores.append(output))
        model(z, vertices)
        self.assertEqual(scores[0].shape, (30 * 29 // 2,))
        torch.testing.assert_close(scores[1], scores[0], rtol=0.02, atol=0.01)


class BiasGelu(MetalTests):
    def test_gelu_table_matches_every_finite_half_input(self):
        values = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.float16))
        finite = values[torch.isfinite(values)].float()
        for mode in ("tanh", "none"):
            expected = kernels.array(F.gelu(finite, approximate=mode))
            actual = mx.take(kernels.gelu_table(mode), kernels.array(finite).view(mx.uint16))
            self.assertTrue(same_bits(actual, expected))

    def test_kernel_preserves_half_bits_and_broadcasts_across_rows(self):
        self.assertIsNotNone(probes.bias_gelu_kernel())
        values = np.arange(65536, dtype=np.uint16)
        for width, mode in ((3072, "tanh"), (256, "none")):
            table = kernels.gelu_table(mode)
            hidden = mx.array(np.tile(values, 3).view(np.float16).reshape(1, -1, width))
            bias = kernels.array(torch.randn(width))
            expected = mx.take(table, (hidden + bias).view(mx.uint16))
            with patch.object(kernels, "metal_bias_gelu", wraps=kernels.metal_bias_gelu) as fused:
                actual = layers._bias_gelu(hidden, bias, table)
                fused.assert_called_once()
            self.assertTrue(same_bits(actual, expected))

    def test_falls_back_after_failed_kernel_probe(self):
        self.addCleanup(probes.bias_gelu_kernel.cache_clear)
        table = kernels.gelu_table("tanh")
        hidden, bias = kernels.array(torch.randn(17, 3072)), kernels.array(torch.randn(3072))
        expected = mx.take(table, (hidden + bias).view(mx.uint16))
        for fail in (RuntimeError, ValueError, None):
            probes.bias_gelu_kernel.cache_clear()
            fallback._reported.clear()
            with patch.object(kernels, "metal_bias_gelu") as fused, redirect_stderr(io.StringIO()) as log:
                if fail:
                    fused.side_effect = fail("kernel unavailable")
                else:
                    fused.side_effect = lambda kernel, x, b, lut: mx.zeros_like(x)
                for _ in range(2):
                    self.assertTrue(same_bits(layers._bias_gelu(hidden, bias, table), expected))
                fused.assert_called_once()
            self.assert_reports(log, "LATO.2 bias and GELU kernel",
                                "kernel unavailable" if fail else "its output differs from the reference")

    def test_other_widths_empty_inputs_and_a_missing_bias_use_the_table(self):
        table = kernels.gelu_table("tanh")
        with patch.object(probes, "bias_gelu_kernel") as probe:
            for shape, bias in (((5, 257), mx.ones(257, mx.float16)), ((0, 256), mx.ones(256, mx.float16)),
                                ((3, 3072), None)):
                hidden = kernels.array(torch.randn(*shape))
                expected = mx.take(table, (hidden if bias is None else hidden + bias).view(mx.uint16))
                self.assertTrue(same_bits(layers._bias_gelu(hidden, bias, table), expected))
            probe.assert_not_called()

    def test_mlp_preserves_the_rounding_of_separate_layers(self):
        for has_bias in (True, False):
            first, last = nn.Linear(64, 256), nn.Linear(256, 64, bias=has_bias)
            separate = nn.Sequential(layers.MetalLinear(first), nn.GELU(approximate="tanh"), layers.MetalLinear(last))
            fused = mlx_backend.convert(nn.Sequential(first, nn.GELU(approximate="tanh"), last))
            for x in (torch.randn(3, 127, 64), torch.randn(5, 64).half()):
                self.assert_same(fused(x), separate(x))
            # A gated residual gives the same with the bias still pending.
            x, gate = torch.randn(73, 64), torch.randn(64).half().float()
            parts = fused.parts(kernels.array(x))
            self.assertEqual(parts[1] is not None, has_bias)
            result = kernels.flow_residual(kernels.array(x, mx.float32), parts, kernels.array(gate, mx.float32))
            self.assert_same(kernels.tensor(result, torch.float32), x + separate(x) * gate)


class ConnectionScores(MetalTests):
    def test_both_orders_give_the_same_scores_as_separate_layers(self):
        predictor = ConnectionPredictor(64)
        fused = mlx_backend.convert(deepcopy(predictor))
        self.assertIsInstance(fused, layers.MetalConnectionPredictor)
        for index in (0, 2):
            predictor.mlp[index] = layers.MetalLinear(predictor.mlp[index])
        for count in (1, 137, 20000):
            u, v = torch.randn(count, 2, 64).unbind(1)
            expected = predictor(u, v)
            self.assertEqual(expected.shape, (count,))
            self.assert_same(fused(u, v), expected)
            self.assert_same(fused(v, u), expected)

    def test_scores_beyond_half_precision_are_rejected_not_dropped(self):
        model = mlx_backend.convert(support.build("topology_decoder"))
        vertices, z = torch.randint(16, (30, 3)), torch.randn(30, 8)
        model(z, vertices)
        z[5] = 1e9  # Finite in FP32. Unchecked, the pairs would only miss the edge threshold.
        with self.assertRaisesRegex(Rejected, "LATO.2 topology decoder produced NaN or infinite"):
            model(z, vertices)
        self.assertIs(check_finite("test", vertices), vertices)


class FlowArithmetic(MetalTests):
    def test_residual_preserves_half_bias_and_fp32_addition_order(self):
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
            self.assert_same(kernels.tensor(actual, torch.float32), expected)

    def test_norm_matches_host_affine_and_modulation_bits(self):
        weight, bias = torch.randn(768), torch.randn(768)
        for x in (torch.ones(1, 768), torch.randn(173, 768), torch.randn(257, 768) * 1e-5,
                  torch.randn(35, 768) + 100):
            plain = kernels.flow_norm(kernels.array(x, mx.float32))
            self.assertTrue(same_bits(plain, kernels.array(F.layer_norm(x, (768,), eps=1e-6))))
            for learned in (False, True):
                if learned:
                    expected = F.layer_norm(x, (768,), weight, bias, eps=1e-6)
                else:
                    expected = F.layer_norm(x, (768,), eps=1e-6) * weight + bias
                actual = kernels.flow_norm(*(kernels.array(t, mx.float32) for t in (x, weight, bias)))
                self.assertTrue(same_bits(actual, kernels.array(expected)))


class VertexFlowTests(MetalTests):
    """The fused stack against Metal layers with everything between them in PyTorch."""

    def setUp(self):
        super().setUp()
        flow = support.published_flow(models.VertexFlow)
        self.reference = mlx_backend._convert(deepcopy(flow)).blocks
        self.stack, = mlx_backend.convert(flow).blocks
        self.phases = rotary_phases(torch.randint(64, (173, 3)), 64)
        self.x, self.mod, self.context = torch.randn(173, 768), torch.randn(1, 768), torch.randn(37, 1024)

    def expected(self, x, mod, context, phases):
        for block in self.reference:
            x = block(x, mod, context, phases)
        return x

    def test_stack_matches_separate_blocks_with_one_warm_readback(self):
        self.assertIsInstance(self.stack, vertex_flow.VertexFlowStack)
        for step in range(3):
            if step:
                self.mod.normal_()
                self.x.normal_()
                self.phases = self.phases.roll(1, dims=0)
                self.context[0].neg_()
            for context in (self.context, torch.zeros_like(self.context)):
                args = self.x, self.mod, context, self.phases
                with patch.object(kernels, "tensor", wraps=kernels.tensor) as readback:
                    actual = self.stack(*args)
                    if step:
                        readback.assert_called_once()
                self.assertIs(self.stack._verified, True)
                self.assert_same(actual, self.expected(*args))

    def test_stack_scopes_the_buffer_cache_to_verified_blocks(self):
        args = self.x, self.mod, self.context, self.phases
        previous = 96 * 1024 ** 2
        original = mx.set_cache_limit(previous)
        self.addCleanup(mx.set_cache_limit, original)
        scoped = [call(512 * 1024 ** 2), call(previous)]
        with patch.object(mx, "set_cache_limit", wraps=mx.set_cache_limit) as limit:
            self.stack(*args)
            self.assertEqual(limit.call_args_list, scoped)
            limit.reset_mock()
            with patch.object(vertex_flow, "_metal_block", side_effect=RuntimeError("block failed")):
                with self.assertRaisesRegex(RuntimeError, "block failed"):
                    self.stack(*args)
            self.assertEqual(limit.call_args_list, scoped)
            limit.reset_mock()
            self.stack._verified = False
            self.stack(*args)
            limit.assert_not_called()
        self.assertEqual(mx.set_cache_limit(previous), previous)

    def test_failed_or_inexact_transforms_use_the_separate_blocks(self):
        for fail in (RuntimeError, ValueError, None):
            self.stack._verified = None
            fallback._reported.clear()
            with (patch.object(kernels, "flow_norm") as norm, patch.object(vertex_flow, "_metal_block") as fused,
                  redirect_stderr(io.StringIO()) as log):
                if fail:
                    norm.side_effect = fail("kernel unavailable")
                else:
                    norm.return_value = mx.zeros(self.x.shape, mx.float16)
                for context in (self.context, torch.zeros_like(self.context), self.context,
                                torch.zeros_like(self.context)):
                    args = self.x, self.mod, context, self.phases
                    self.assert_same(self.stack(*args), self.expected(*args))
                    self.assertIs(self.stack._verified, False)
                self.assertEqual(norm.call_count, 1 if fail else 2)
                fused.assert_not_called()
            self.assert_reports(log, "LATO.2 vertex flow stack",
                                "kernel unavailable" if fail else "its output differs from the reference")

    def test_heads_disable_an_unavailable_or_inexact_kernel(self):
        args = self.x, self.mod, self.context, self.phases
        for fail in (RuntimeError, ValueError, None):
            for block in self.stack.blocks:
                block.self_attn._heads_verified = None
            fallback._reported.clear()
            with patch.object(kernels, "metal_vertex_heads") as fused, redirect_stderr(io.StringIO()) as log:
                if fail:
                    fused.side_effect = fail("kernel unavailable")
                else:
                    fused.return_value = [mx.zeros((1, 12, 173, 64), mx.float16)] * 3
                for _ in range(3):
                    self.assert_same(self.stack(*args), self.expected(*args))
                self.assertEqual(fused.call_count, 2)  # Once for each block.
            self.assert_reports(log, "LATO.2 vertex attention heads kernel",
                                "kernel unavailable" if fail else "its output differs from the reference")

    def test_heads_kernel_preserves_half_bits(self):
        layer = self.stack.blocks[0].self_attn.layer
        bias = torch.randn(3, 12, 64).half()
        packed = torch.randn(173, 3, 12, 64).half()
        packed[-1, :, 0] = 0
        # Cover ties, signed zero and small values in the unrotated V head.
        bias[2, 0, :4] = torch.tensor([2 ** -11, 2 ** -11, -0., 2 ** -24])
        packed[:, 2, 0, :4] = torch.tensor([1., 1. + 2 ** -10, -0., 0.])
        for b in (None, bias):
            q, k, v = (packed if b is None else packed + b).float().unbind(1)
            expected = layer.q_rms_norm(rotate(q, self.phases)), layer.k_rms_norm(rotate(k, self.phases)), v
            actual = kernels.metal_vertex_heads(
                layer, kernels.array(packed), None if b is None else kernels.array(b.flatten()), self.phases)
            for head, ref in zip(actual, expected, strict=True):
                self.assert_same(kernels.tensor(head, torch.float16), ref.transpose(0, 1)[None].half().contiguous())

    def test_guidance_reuses_only_the_first_self_attention_after_checking_its_input(self):
        first, second = (block.self_attn for block in self.stack.blocks)
        plain = vertex_flow.VertexSelfAttention(first.layer, share_guidance=False)
        x, phases = self.x.clone(), self.phases.clone()
        x[0, 0] = 0.0
        with patch.object(mx.fast, "scaled_dot_product_attention",
                          wraps=mx.fast.scaled_dot_product_attention) as attention:
            def calls(layer):
                before = attention.call_count
                actual = layer(x, phases)
                used = attention.call_count - before
                self.assert_same(actual, vertex_flow.VertexSelfAttention(layer.layer, False)(x, phases))
                return used

            self.assertEqual([calls(first), calls(first), calls(first)], [1, 0, 1])
            for change in (lambda: x.__setitem__((0, 0), -0.0), lambda: x.__setitem__((1, 2), 7.0),
                           lambda: phases.__setitem__((3, 4), 1j)):
                change()  # In place, so neither identity nor address tells.
                self.assertEqual(calls(first), 1)
            self.assertEqual([calls(second), calls(second), calls(plain)], [1, 1, 1])

    def test_conditioning_survives_the_null_branch_but_not_context_edits(self):
        cross = self.stack.blocks[0].cross_attn
        null = torch.zeros_like(self.context)
        steps = ((self.context, 1, 1), (null, 1, 1), (self.context.clone(), 0, 1), (null, 0, 0),
                 (self.context, 1, 1), (self.context[:-1], 1, 1), (null[:-1], 1, 1))
        for step, (context, projections, attentions) in enumerate(steps):
            if step == 4:
                self.context[0].neg_()
            x = torch.randn(173, 768)
            expected = self.reference[0].cross_attn(x, context)
            to_kv = cross.layer.to_kv
            with (patch.object(to_kv, "project", wraps=to_kv.project) as project,
                  patch.object(mx.fast, "scaled_dot_product_attention",
                               wraps=mx.fast.scaled_dot_product_attention) as attention):
                actual = cross(x, context)
                self.assertEqual((project.call_count, attention.call_count), (projections, attentions))
            self.assert_same(actual.contiguous(), expected)

    def test_other_layouts_keep_separate_layers(self):
        args = dict(resolution=64, in_channels=32, out_channels=32, model_channels=768, cond_channels=64,
                    num_blocks=1, num_heads=12, use_density=True)
        for changes in (dict(qk_rms_norm=False), dict(qk_rms_norm=True, num_heads=8),
                        dict(qk_rms_norm=True, qk_rms_norm_cross=True)):
            args.update(changes)
            flow = checkpoints.build(models.VertexFlow, args, support.random_state(models.VertexFlow, args))
            self.assertNotIsInstance(mlx_backend.convert(flow).blocks[0], vertex_flow.VertexFlowStack)


class TopologyFlowTests(MetalTests):
    def setUp(self):
        super().setUp()
        flow = support.published_flow(models.TopologyFlow)
        self.reference = mlx_backend._convert(deepcopy(flow)).blocks
        self.stack, = mlx_backend.convert(flow).blocks
        self.args = [torch.randn(173, 768), torch.randn(1, 768),
                     rotary_phases(torch.randint(1024, (173, 3)), 64), torch.randn(37, 768)]

    def expected(self):
        x, *rest = self.args
        for block in self.reference:
            x = block(x, *rest)
        return x

    def test_stack_matches_separate_blocks_and_rechecks_lengths(self):
        self.assertIsInstance(self.stack, topology_flow.TopologyFlowStack)
        args = self.args
        for step in range(5):
            args[0].normal_()
            args[1].normal_()
            args[2] = args[2].roll(1, dims=0)
            if step == 2:
                args[3][0].neg_()
            if step == 3:
                args[3] = args[3][:-1]
            if step == 4:
                args[0], args[2] = args[0][:-1], args[2][:-1]
            expected = self.expected()
            with (patch.object(mx.fast, "scaled_dot_product_attention",
                               wraps=mx.fast.scaled_dot_product_attention) as sdpa,
                  patch.object(kernels, "tensor", wraps=kernels.tensor) as readback):
                actual = self.stack(*args)
                # Each new pair of lengths runs the reference before the trial.
                self.assertEqual(sdpa.call_count, 8 if step in (0, 3, 4) else 4)
                if step == 1:
                    readback.assert_called_once()
            self.assertFalse(self.stack._disabled)
            self.assert_same(actual, expected)

    def test_context_is_projected_once_until_it_changes(self):
        self.stack(*self.args)
        layer = self.stack.blocks[1].layer
        for edit, calls in ((lambda c: c, 0), (lambda c: c.clone(), 0), (lambda c: c.neg_(), 1), (lambda c: c[:5], 1)):
            self.args[3] = edit(self.args[3])
            expected = self.expected()
            with patch.object(layer.kv_ca, "forward", wraps=layer.kv_ca.forward) as project:
                self.assert_same(self.stack(*self.args), expected)
                self.assertEqual(project.call_count, calls)

    def test_a_failed_head_check_keeps_the_reference_path(self):
        fused = kernels.metal_topology_heads
        expected = self.expected()
        for fail_self in (RuntimeError, ValueError, None):
            fallback._reported.clear()
            self.stack._disabled = False
            for block in self.stack.blocks:
                block.heads_verified = None

            def faulty(packed, norms, phases):
                if fail_self:
                    raise fail_self("kernel unavailable")
                if phases is None:
                    return (mx.zeros((1, 12, 173, 64), mx.float16),)
                return fused(packed, norms, phases)

            with (patch.object(kernels, "metal_topology_heads", side_effect=faulty) as heads,
                  redirect_stderr(io.StringIO()) as log):
                for _ in range(2):
                    self.assert_same(self.stack(*self.args), expected)
                    self.assertTrue(self.stack._disabled)
                self.assertEqual(heads.call_count, 2 if fail_self else 4)
            self.assert_reports(log, "LATO.2 topology attention heads kernel",
                                "kernel unavailable" if fail_self else "its output differs from the reference")

    def test_a_failed_stack_check_keeps_the_residuals_in_pytorch(self):
        expected = self.expected()
        for failure in (None, RuntimeError, ValueError):
            fallback._reported.clear()
            self.stack._disabled = False
            with (patch.object(self.stack, "_metal", return_value=torch.zeros_like(expected)) as fused,
                  redirect_stderr(io.StringIO()) as log):
                if failure:
                    fused.side_effect = failure("kernel unavailable")
                for _ in range(2):
                    self.assert_same(self.stack(*self.args), expected)
                    self.assertTrue(self.stack._disabled)
                fused.assert_called_once()
            self.assert_reports(log, "LATO.2 topology flow stack",
                                "kernel unavailable" if failure else "its output differs from the reference")

    def test_other_layouts_keep_separate_layers(self):
        args = dict(z_dim=16, hidden_size=768, depth=1, num_heads=12, cond_in_dim=8)
        for changes in (dict(qk_norm_eps=1e-6), dict(qk_norm_eps=1e-5, num_heads=8)):
            args.update(changes)
            flow = checkpoints.build(models.TopologyFlow, args, support.random_state(models.TopologyFlow, args))
            self.assertNotIsInstance(mlx_backend.convert(flow).blocks[0], topology_flow.TopologyFlowStack)


if __name__ == "__main__":
    unittest.main()
