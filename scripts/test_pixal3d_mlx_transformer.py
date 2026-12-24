"""Model-free Metal parity checks against the pinned Pixal3D MLX operators."""
import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipUnless(mx and mx.metal.is_available(), "requires MLX on Apple Silicon")
class TransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "runtimes/pixal3d/mlx/upstream"))
        cls.addClassCleanup(sys.path.pop, 0)
        from pixalmlx.models.sparse_structure_flow import MultiHeadAttention
        # The job entrypoint holds both files in one namespace.
        cls.transformer = ModuleType("pixal3d_overlay")
        for name in ("mlx_fallback.py", "pixal3d_mlx_transformer.py"):
            path = root / "crates/core/src" / name
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), cls.transformer.__dict__)
        cls.attention = MultiHeadAttention

    def setUp(self):
        mx.random.seed(42)
        self.args = SimpleNamespace(compile_transformer=True, quantize=0, ffn_chunk_size=0)
        self.layer = self.attention(1536, 12)
        for norm in (self.layer.q_rms_norm, self.layer.k_rms_norm):
            norm.gamma = mx.random.normal((12, 128))
        self.block = SimpleNamespace(self_attn=self.layer)
        self.model = SimpleNamespace(num_heads=12, model_channels=1536, compute_dtype=None,
                                     blocks=[self.block])
        self.metadata = {}

    def install(self):
        self.transformer._meshharbor_accelerate(self.model, self.args, self.metadata, "ss")

    def test_fused_outputs_match_pinned_qk_including_grid_boundaries(self):
        from pixalmlx.modules.rope import build_rope_phases, apply_rope
        phases = build_rope_phases(16, 128)
        kernel = self.transformer._meshharbor_qk_kernel()
        norms = (self.layer.q_rms_norm, self.layer.k_rms_norm)
        for n in (1, 17, 1283, 4096):
            with self.subTest(tokens=n):
                packed = mx.random.normal((n, 3, 12, 128))
                packed[0, 0] = 0
                qk = kernel(
                    inputs=[packed, norms[0].gamma, norms[1].gamma, phases[:n]],
                    grid=(n * 12 * 32, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(n, 12, 128)] * 2, output_dtypes=[mx.float32] * 2,
                )
                for i, result in enumerate(qk):
                    expected = apply_rope(norms[i](packed[:, i]), phases[:n])
                    self.assertTrue(mx.array_equal(result.view(mx.uint32), expected.view(mx.uint32)).item())

    def test_checks_both_outputs_once_then_uses_native_sdpa(self):
        x = mx.random.normal((17, 1536))
        phases = mx.random.normal((17, 64, 2))
        self.install()
        for value in (x, x * 1.25):
            actual = self.block.self_attn(value, rope_phases=phases)
            expected = self.layer(value, rope_phases=phases)
            self.assertTrue(mx.array_equal(actual, expected).item())
            self.assertIs(self.metadata["ss_fused_qk"], True)

    def test_failed_probe_or_bad_keys_fall_back_for_the_whole_flow(self):
        from pixalmlx.modules.rope import apply_rope
        x = mx.random.normal((17, 1536))
        phases = mx.random.normal((17, 64, 2))
        original = self.layer(x, rope_phases=phases)

        def wrong_key(**kwargs):
            packed = kwargs["inputs"][0]
            q = apply_rope(self.layer.q_rms_norm(packed[:, 0]), phases)
            return q, mx.zeros_like(q)

        for reason, message in ((RuntimeError("Metal compilation failed"), "Metal compilation failed"),
                                (ValueError("threadgroup too large"), "threadgroup too large"),
                                (wrong_key, "its output differs from the reference")):
            with self.subTest(reason=reason):
                self.block.self_attn = self.layer
                kernel = Mock(side_effect=reason)
                with (patch.object(self.transformer, "_meshharbor_qk_kernel", return_value=kernel),
                      redirect_stderr(io.StringIO()) as log):
                    self.install()
                    for _ in range(2):
                        actual = self.block.self_attn(x, rope_phases=phases)
                        self.assertTrue(mx.array_equal(actual, original).item())
                self.assertIs(self.metadata["ss_fused_qk"], False)
                kernel.assert_called_once()
                self.assertEqual(log.getvalue(), "MeshHarbor: Pixal3D ss Q/K kernel disabled, "
                                                 f"using the slower reference path: {message}\n")

    def test_errors_after_a_successful_check_are_not_hidden(self):
        x, phases = mx.random.normal((17, 1536)), mx.random.normal((17, 64, 2))
        kernel = Mock(wraps=self.transformer._meshharbor_qk_kernel())
        with patch.object(self.transformer, "_meshharbor_qk_kernel", return_value=kernel):
            self.install()
            self.block.self_attn(x, rope_phases=phases)
            self.assertIs(self.metadata["ss_fused_qk"], True)
            kernel.side_effect = RuntimeError("out of memory")
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self.block.self_attn(x, rope_phases=phases)

    def test_paired_structure_ffn_preserves_chunks_weights_and_final_values(self):
        from pixalmlx.models.sparse_structure_flow import FeedForward
        from pixalmlx.transformer_runtime import configure_selective_compile
        self.args.ffn_chunk_size = 2048
        original = FeedForward(16, 32)
        original.chunk_size = 2048
        original.selective_compile = True
        self.block.mlp = original
        self.install()
        configure_selective_compile(self.model, True)
        paired = self.block.mlp
        self.assertIs(paired.mlp_0, original.mlp_0)
        self.assertIs(paired.mlp_2, original.mlp_2)
        self.assertEqual(self.model.eval_every, 1)
        self.assertTrue(self.metadata["ss_paired_ffn"])
        for rows in (4096, 2049):
            x = mx.random.normal((rows, 16))
            with patch.object(mx, "async_eval", wraps=mx.async_eval) as submit:
                self.assertTrue(mx.array_equal(paired(x), original(x)).item())
                self.assertEqual(submit.call_count, 2 if rows == 4096 else 0)

    def test_sparse_flow_uses_its_own_probe_and_never_pairs_the_ffn(self):
        self.args.ffn_chunk_size = 2048
        self.layer.apply(lambda weight: weight.astype(mx.float16))
        self.transformer._meshharbor_accelerate(self.model, self.args, self.metadata, "hr")
        x = mx.random.normal((17, 1536))
        phases = mx.random.normal((17, 64, 2))
        expected = self.layer(x, rope_phases=phases)
        actual = self.block.self_attn(x, rope_phases=phases)
        self.assertTrue(mx.array_equal(expected, actual).item())
        self.assertEqual(self.metadata, {"hr_fused_qk": True})

    def test_large_or_missing_rotary_inputs_skip_kernel_dispatch(self):
        sentinel = object()
        self.block.self_attn = Mock(return_value=sentinel)
        with patch.object(self.transformer, "_meshharbor_qk_kernel") as compile_kernel:
            self.install()
            for n, phases in ((4097, mx.zeros((4097, 64, 2))), (17, None)):
                result = self.block.self_attn(mx.zeros((n, 1536)), rope_phases=phases)
                self.assertIs(result, sentinel)
            compile_kernel.assert_not_called()
        self.assertIs(self.metadata["ss_fused_qk"], False)

    def test_unsupported_profiles_keep_original_layers(self):
        self.args.ffn_chunk_size = 2048
        for compile_transformer, quantize, dtype in (
            (False, 0, None), (True, 4, None), (True, 8, None), (True, 0, mx.float16),
        ):
            self.args.compile_transformer = compile_transformer
            self.args.quantize = quantize
            self.model.compute_dtype = dtype
            self.install()
            self.assertIs(self.block.self_attn, self.layer)
            self.assertIs(self.metadata["ss_fused_qk"], False)
            self.assertIs(self.metadata["ss_paired_ffn"], False)


if __name__ == "__main__":
    unittest.main()
