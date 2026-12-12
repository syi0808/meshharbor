"""Paired SS sampler microbenchmark on real MLX, without model downloads."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "crates/core/src"), str(root / "runtimes/pixal3d/mlx/upstream")]
    import mlx.core as mx
    from pixalmlx.conditioning import ZeroConditioning
    from pixalmlx.models.pixal3d_flow import Pixal3DSparseStructureFlowModel
    from pixalmlx.samplers import flow_euler_sample
    from pixal3d_mlx_transformer import _meshharbor_accelerate

    if not mx.metal.is_available():
        parser.error("requires MLX with Metal")
    mx.set_cache_limit(128 * 1024 ** 2)
    mx.random.seed(42)
    # Same widths, grid and guidance as production. Share the exact same
    # parameters between two short stacks to isolate execution from loading.
    pinned = Pixal3DSparseStructureFlowModel(num_blocks=4)
    managed = Pixal3DSparseStructureFlowModel(num_blocks=4)
    managed.update(pinned.parameters())
    noise = mx.random.normal((1, 8, 16, 16, 16))
    context = {"global": mx.random.normal((1, 5, 1024)), "proj": mx.random.normal((1, 4096, 1024))}
    negative = ZeroConditioning({k: mx.zeros_like(v) for k, v in context.items()})
    mx.eval(pinned.parameters(), managed.parameters(), noise, context, negative)
    flags = {}
    settings = SimpleNamespace(compile_transformer=True, quantize=0, ffn_chunk_size=2048)
    _meshharbor_accelerate(managed, settings, flags, "ss")

    models = {"pinned": pinned, "managed": managed}
    samples = {key: [] for key in models}
    for i in range(args.pairs + 1):
        outputs = {}
        for name in (list(models) if i % 2 == 0 else list(reversed(models))):
            start = time.perf_counter()
            result = flow_euler_sample(models[name], noise, context, negative, steps=1,
                                       verbose=False, selective_compile=True, ffn_chunk_size=2048)
            mx.eval(result)
            elapsed = time.perf_counter() - start
            if i:  # Exclude JIT compilation and the initial parity probe.
                samples[name].append(round(elapsed * 1000, 3))
            outputs[name] = result.view(mx.uint32)
        if not mx.array_equal(outputs["pinned"], outputs["managed"]).item():
            raise RuntimeError(f"Sampler output differs at pair {i}")
    medians = {name: statistics.median(values) for name, values in samples.items()}
    print(json.dumps(dict(device=mx.device_info()["device_name"], mlx=mx.__version__,
                          blocks=4, tokens=4096, flags=flags, identical=True,
                          median_ms=medians, samples_ms=samples), indent=2))


if __name__ == "__main__":
    main()
