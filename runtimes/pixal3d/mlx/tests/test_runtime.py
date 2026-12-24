import mlx.core as mx
import mlx.nn as nn
import pytest

from pixalmlx.runtime import BoundedCache, InferenceRuntime


def test_bounded_lru_cache_and_oversized_bypass():
    cache = BoundedCache(32, max_entries=2)
    cache["first"] = mx.ones((4,))
    cache["second"] = mx.ones((4,))
    cache["first"]
    cache["third"] = mx.ones((4,))
    assert "second" not in cache
    cache["large"] = mx.ones((100,))
    assert "large" not in cache
    assert cache.used_bytes == 32
    cache.clear()
    assert cache.used_bytes == 0


def test_runtime_reuses_models_and_restores_global_limits_after_failure(tmp_path):
    original = mx.set_memory_limit(8_000_000_000)
    loads = []
    try:
        with pytest.raises(RuntimeError, match="test failure"):
            with InferenceRuntime(memory_budget_bytes=6_000_000_000, model_cache_bytes=1024) as runtime:
                first = runtime.load_model("tiny", lambda: nn.Linear(4, 4), lambda model: loads.append(1))
                second = runtime.load_model("tiny", lambda: pytest.fail("Unexpected reload"), lambda model: None)
                assert first is second
                with runtime.job(tmp_path / "failed.json"):
                    runtime.advance("tiny")
                    raise RuntimeError("test failure")
        assert loads == [1]
        assert runtime.closed
        assert not runtime.models
        assert (tmp_path / "failed.json").is_file()
        observed = mx.set_memory_limit(8_000_000_000)
        assert observed == 8_000_000_000
    finally:
        mx.set_memory_limit(original)


def test_runtime_reports_memory_guideline_overshoot_without_claiming_a_hard_cap(monkeypatch):
    with InferenceRuntime(memory_budget_bytes=6_000_000_000, model_cache_bytes=0, feature_cache_bytes=0) as runtime:
        monkeypatch.setattr(mx, "get_peak_memory", lambda: 6_500_000_000)
        report = runtime.report()
        assert report["memory_budget_is_hard_limit"] is False
        assert report["memory_budget_exceeded"] is True
        assert report["memory_budget_excess_bytes"] == 500_000_000
