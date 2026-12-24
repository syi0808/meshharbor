"""Small random LATO.2 models shared by the tests."""

import importlib.util
import json
import sys
from pathlib import Path

import torch

RUNTIME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNTIME))

HAS_MLX = importlib.util.find_spec("mlx") is not None
NEEDS_MLX = "MLX is not installed"

from lato2 import checkpoints, models  # noqa: E402

COND = 32
DINO_ARGS = dict(channels=COND, depth=1, heads=2, registers=2)
FLOW = dict(model_channels=48, cond_channels=COND, num_blocks=2, num_heads=4, mlp_ratio=4, qk_rms_norm=True)
CONFIGS = {
    "structure_flow": dict(FLOW, resolution=2, in_channels=8, out_channels=8),
    "structure_decoder": dict(out_channels=1, latent_channels=8, num_res_blocks=1,
                              num_res_blocks_middle=1, channels=[16, 8, 8]),
    "vertex_flow": dict(FLOW, resolution=8, in_channels=8, out_channels=8, use_density=True),
    "vertex_decoder": dict(
        encoder_cfg={}, expander_cfg=dict(model_channels=48, num_blocks=2, num_heads=4), resolution=16,
        decoder_cfg=[dict(in_channels=64, model_channels=32, out_channels=32, context_channels=24,
                          num_blocks=1, num_heads=2, resolution=16)], latent_dim=8, window_size=4),
    "offset_head": dict(feat_dim=32),
    "topology_flow": dict(z_dim=8, hidden_size=48, depth=2, num_heads=4, max_vertices=600,
                          num_discrete=16, cond_in_dim=24),
    "topology_decoder": dict(z_dim=8, hidden_dim=48, num_heads=4, num_discrete=16, dtype="bfloat16",
                             num_hybrid_stages=1, num_flash_per_stage=1),
    "voxel_encoder": dict(in_channels=1, cond_in_dim=24, num_downsamples=1, base_channels=8, blocks_per_level=1),
}
# What the checkpoints store besides the constructor's arguments.
SETTINGS = {
    "vertex_flow": dict(max_vertex_num=100, dino_version="dinov2_vitl14_reg", image_resolution=518, latent_dim=8),
    "vertex_decoder": dict(resolution=16, min_resolution=8),
    "topology_flow": dict(latent_scale=0.25),
    "voxel_encoder": dict(resolution=8),
}
CLASSES = {name: entry[-1] for name, entry in {**checkpoints.LATO2, **checkpoints.TRELLIS}.items()}


def random_state(cls, args, seed=0):
    """Random tensors for every parameter that a model declares."""
    with torch.device("meta"):
        shapes = {key: value.shape for key, value in cls(**args).state_dict().items()}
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


def model_state(name):
    state = random_state(CLASSES[name], CONFIGS[name])
    if name == "structure_decoder":
        # Occupy some cells, not all or none.
        state["out_layer.2.bias"].zero_()
    if name == "vertex_decoder":
        # Keep one vertex in each cell.
        state["decoder_vtx.0.upsample.pruning_head.mlp.2.bias"].fill_(-20.0)
    return state


def build(name):
    return checkpoints.build(CLASSES[name], CONFIGS[name], model_state(name))


def published_flow(cls, blocks=2, seed=0):
    """A flow model with the published widths, for which the fused Metal kernels are made."""
    args = {
        models.VertexFlow: dict(resolution=64, in_channels=32, out_channels=32, model_channels=768,
                                cond_channels=1024, num_blocks=blocks, num_heads=12, qk_rms_norm=True,
                                use_density=True),
        models.TopologyFlow: dict(z_dim=16, hidden_size=768, depth=blocks, num_heads=12, max_vertices=10000,
                                  num_discrete=1024, cond_in_dim=256),
    }[cls]
    return checkpoints.build(cls, args, random_state(cls, args, seed))


def write_weights(directory):
    """A complete weights directory with tiny models, and a stand-in for BiRefNet."""
    from safetensors.torch import save_file

    for folder in ("lato2", "trellis/ckpts", "dinov2/checkpoints", checkpoints.BACKGROUND_REMOVER):
        (directory / folder).mkdir(parents=True)
    for name, (stem, cls) in checkpoints.LATO2.items():
        state = model_state(name)
        # The published files also hold the parts that only training uses.
        state.update({key + "extra": torch.zeros(1) for key in getattr(cls, "UNUSED_KEYS", ())})
        config = {"args": CONFIGS[name], **SETTINGS.get(name, {})}
        torch.save({"config": config, "state_dict": state}, directory / f"lato2/{stem}.pt")
    for name, (stem, upstream_name, _) in checkpoints.TRELLIS.items():
        base = directory / "trellis/ckpts"
        (base / f"{stem}.json").write_text(
            json.dumps({"name": upstream_name, "args": CONFIGS[name]}), encoding="utf-8")
        save_file(model_state(name), base / f"{stem}.safetensors")
    state = random_state(models.DinoV2, DINO_ARGS)
    torch.save({**state, "mask_token": torch.zeros(1, COND), "norm.weight": torch.zeros(COND)},
               directory / checkpoints.DINO)
    remover = directory / checkpoints.BACKGROUND_REMOVER
    for name, text in BACKGROUND_REMOVER.items():
        (remover / name).write_text(text, encoding="utf-8")
    # Saved in half precision like the published file. The matte is the red channel.
    save_file({"layer.weight": torch.tensor([[60.0, 0, 0]]).half(), "layer.bias": torch.zeros(1).half()},
              remover / "model.safetensors", metadata={"format": "pt"})


BACKGROUND_REMOVER = {
    "config.json": json.dumps({
        "architectures": ["BiRefNet"],
        "auto_map": {"AutoConfig": "BiRefNet_config.BiRefNetConfig",
                     "AutoModelForImageSegmentation": "birefnet.BiRefNet"},
        "torch_dtype": "float16",
    }),
    "BiRefNet_config.py": """
from transformers import PretrainedConfig


class BiRefNetConfig(PretrainedConfig):
    model_type = "SegformerForSemanticSegmentation"
""",
    "birefnet.py": """
import torch
from transformers import PreTrainedModel

from .BiRefNet_config import BiRefNetConfig


class BiRefNet(PreTrainedModel):
    config_class = BiRefNetConfig

    def __init__(self, config):
        super().__init__(config)
        self.layer = torch.nn.Linear(3, 1)
        self.post_init()

    def forward(self, x):
        return [None, self.layer(x.movedim(1, -1)).movedim(-1, 1)]
""",
}
