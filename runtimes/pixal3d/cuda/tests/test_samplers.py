import pytest

from pixalcuda.samplers import check_overrides, tuned_params

DEFAULTS = {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.7, "guidance_interval": [0.6, 1.0], "rescale_t": 5.0}


def test_settings_replace_defaults_without_changing_them():
    params = tuned_params(DEFAULTS, {"steps": 20, "guidance_start": 0.2, "guidance_strength": 3})
    assert params == {**DEFAULTS, "steps": 20, "guidance_strength": 3, "guidance_interval": (0.2, 1.0)}
    assert tuned_params(DEFAULTS, {"guidance_end": 0.9})["guidance_interval"] == (0.6, 0.9)
    assert tuned_params(DEFAULTS, {}) == {**DEFAULTS, "guidance_interval": (0.6, 1.0)}
    assert DEFAULTS["guidance_interval"] == [0.6, 1.0]


def test_known_settings_are_accepted():
    overrides = {"shape_slat_sampler": {"steps": 1, "guidance_rescale": 0}, "tex_slat_sampler": {"rescale_t": 2.5}}
    assert check_overrides(overrides) is overrides
    assert check_overrides({}) == {}


@pytest.mark.parametrize("overrides,message", [
    ([], "JSON object"),
    ({"shape_slat_sampler": 12}, "one object per sampler"),
    ({"shape_sampler": {}}, "Unknown sampler: shape_sampler"),
    ({"shape_slat_sampler": {"step": 12}}, "Unknown sampler setting: shape_slat_sampler.step"),
    ({"shape_slat_sampler": {"guidance_interval": [0, 1]}}, "Unknown sampler setting"),
    ({"shape_slat_sampler": {"steps": 0}}, "positive integer"),
    ({"shape_slat_sampler": {"steps": 2.5}}, "positive integer"),
    ({"shape_slat_sampler": {"steps": True}}, "finite number"),
    ({"shape_slat_sampler": {"rescale_t": "3"}}, "finite number"),
    ({"shape_slat_sampler": {"rescale_t": float("nan")}}, "finite number"),
])
def test_anything_else_is_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        check_overrides(overrides)
