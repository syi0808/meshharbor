"""Small random TRELLIS models shared by the tests."""

import importlib.util
import json
import sys
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNTIME))

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MLX = importlib.util.find_spec("mlx") is not None
NEEDS_TORCH = "PyTorch is not installed"
NEEDS_MLX = "MLX is not installed"
NEEDS_BOTH = "MLX and PyTorch are not both installed"

COND = 24
CLIP = dict(vocab_size=64, hidden_size=COND, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=2, max_position_embeddings=77, hidden_act="quick_gelu",
            layer_norm_eps=1e-5)
FLOW = dict(in_channels=8, out_channels=8, model_channels=48, cond_channels=COND, num_blocks=2,
            num_heads=4, mlp_ratio=4, pe_mode="ape", qk_rms_norm=True)
CONFIGS = {
    "structure_flow": dict(FLOW, resolution=4, patch_size=1),
    "structure_decoder": dict(out_channels=1, latent_channels=8, num_res_blocks=1,
                              num_res_blocks_middle=1, channels=[24, 16, 8]),
    "latent_flow": dict(FLOW, resolution=16, patch_size=2, num_io_res_blocks=2, io_block_channels=[16]),
    "mesh_decoder": dict(resolution=16, model_channels=256, latent_channels=8, num_blocks=2,
                         num_heads=4, mlp_ratio=4, attn_mode="swin", window_size=8,
                         representation_config={"use_color": True}),
}
CLASSES = {"structure_flow": "StructureFlow", "structure_decoder": "StructureDecoder",
           "latent_flow": "LatentFlow", "mesh_decoder": "MeshDecoder"}


def random_state(factory, seed=0):
    """Random tensors for every parameter that a PyTorch model declares."""
    import torch

    with torch.device("meta"):
        shapes = {key: value.shape for key, value in factory().state_dict().items()}
    random = torch.Generator().manual_seed(seed)
    state = {}
    for key, shape in shapes.items():
        value = torch.randn(shape, generator=random)
        # Keep activations near one: weights by fan-in, norm scales around one.
        if key.endswith("gamma") or ("norm" in key and key.endswith("weight")):
            state[key] = 1 + 0.1 * value
        else:
            state[key] = value * (shape[1:].numel() ** -0.5 if len(shape) > 1 else 0.1)
    return state


def model_state(name, use_fp16=False):
    from trellis_text.torch_backend import models

    config = dict(CONFIGS[name], use_fp16=use_fp16)
    state = random_state(lambda: getattr(models, CLASSES[name])(**config))
    if use_fp16:
        torso = ("blocks.", "input_blocks.", "middle_block.", "out_blocks.", "upsample.")
        norms = ("norm", "act_layers.0", "out_layers.1")
        state = {key: value.half() if key.startswith(torso) and not any(n in key for n in norms) else value
                 for key, value in state.items()}
    return config, state


def write_weights(directory):
    """A complete weights directory with tiny models and a word-level tokenizer."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    from trellis_text.checkpoints import CHECKPOINTS
    from trellis_text.torch_backend.clip_text import CLIPTextEncoder

    for name, (base, upstream_name) in CHECKPOINTS.items():
        config, state = model_state(name)
        if name == "structure_decoder":
            # Occupy some cells, not all or none.
            state["out_layer.2.bias"] = torch.zeros(1)
        path = directory / f"{base}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": upstream_name, "args": config}), encoding="utf-8")
        save_file(state, directory / f"{base}.safetensors")
    sampler = {"name": "FlowEulerGuidanceIntervalSampler", "args": {"sigma_min": 1e-5},
               "params": {"steps": 3, "cfg_strength": 2.0, "cfg_interval": [0.5, 0.95], "rescale_t": 3.0}}
    (directory / "model/pipeline.json").write_text(json.dumps({
        "name": "TrellisTextTo3DPipeline",
        "args": {"sparse_structure_sampler": sampler, "slat_sampler": sampler,
                 "slat_normalization": {"mean": [0.1] * 8, "std": [1.5] * 8}},
    }), encoding="utf-8")
    clip = directory / "clip"
    clip.mkdir()
    (clip / "config.json").write_text(json.dumps({"text_config": CLIP}), encoding="utf-8")
    save_file(random_state(lambda: CLIPTextEncoder(CLIP)), clip / "model.safetensors")
    words = Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1, "blue": 2, "cup": 3}, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.save(str(clip / "tokenizer.json"))
    (clip / "tokenizer_config.json").write_text('{"pad_token": {"content": "<pad>"}}', encoding="utf-8")
