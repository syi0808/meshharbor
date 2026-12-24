"""Small checkpoints with random weights that have the layout of the real ones."""

import json
import struct
from pathlib import Path

import torch

from trellis2.backends.torch_ops import TorchOps
from trellis2.models import StructureDecoder

TYPES = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}

FLOW = dict(
    in_channels=8, out_channels=8, model_channels=48, cond_channels=32, num_blocks=2,
    num_heads=4, mlp_ratio=4, pe_mode="rope", share_mod=True, qk_rms_norm=True,
    qk_rms_norm_cross=True, dtype="bfloat16",
)
VOXELS = dict(
    out_channels=7, model_channels=[64, 32, 16], latent_channels=8, num_blocks=[1, 1, 0],
    block_type=["SparseConvNeXtBlock3d"] * 3, up_block_type=["SparseResBlockC2S3d"] * 2,
    use_fp16=True,
)
STRUCTURE = dict(
    out_channels=1, latent_channels=8, num_res_blocks=1, num_res_blocks_middle=1,
    channels=[16, 8], use_fp16=True,
)
DINOV3 = dict(
    hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2,
    num_register_tokens=4, patch_size=16, image_size=224, rope_theta=100.0, hidden_act="gelu",
    layer_norm_eps=1e-5, use_gated_mlp=False, query_bias=True, key_bias=False, value_bias=True,
    proj_bias=True, mlp_bias=True, model_type="dinov3_vit",
)


def write_safetensors(path, tensors):
    header, chunks, offset = {}, [], 0
    for name, tensor in tensors.items():
        data = bytes(tensor.contiguous().flatten().view(torch.uint8).numpy())
        header[name] = {
            "dtype": TYPES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    header = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(chunks))


def read_safetensors(path):
    data = bytearray(path.read_bytes())
    start = 8 + struct.unpack("<Q", data[:8])[0]
    types = {name: dtype for dtype, name in TYPES.items()}
    return {
        name: torch.frombuffer(
            data[start + item["data_offsets"][0] : start + item["data_offsets"][1]],
            dtype=types[item["dtype"]],
        ).reshape(item["shape"])
        for name, item in json.loads(data[8:start]).items()
    }


class CpuOps(TorchOps):
    """PyTorch on the CPU, without the safetensors package."""

    def __init__(self):
        super().__init__("cpu")

    def load(self, path):
        return read_safetensors(Path(path))


def _linear(tensors, name, inputs, outputs, bias=True):
    tensors[f"{name}.weight"] = torch.randn(outputs, inputs) / inputs**0.5
    if bias:
        tensors[f"{name}.bias"] = torch.randn(outputs) * 0.1


def _norm(tensors, name, channels):
    tensors[f"{name}.weight"] = torch.rand(channels) + 0.5
    tensors[f"{name}.bias"] = torch.randn(channels) * 0.1


def _conv(tensors, name, inputs, outputs, sparse):
    shape = (outputs, 3, 3, 3, inputs) if sparse else (outputs, inputs, 3, 3, 3)
    tensors[f"{name}.weight"] = torch.randn(shape) / (27 * inputs) ** 0.5
    tensors[f"{name}.bias"] = torch.randn(outputs) * 0.1


def flow_tensors(arguments):
    tensors, width = {}, arguments["model_channels"]
    head = (arguments["num_heads"], width // arguments["num_heads"])
    hidden = int(width * arguments["mlp_ratio"])
    _linear(tensors, "input_layer", arguments["in_channels"], width)
    _linear(tensors, "t_embedder.mlp.0", 256, width)
    _linear(tensors, "t_embedder.mlp.2", width, width)
    _linear(tensors, "adaLN_modulation.1", width, 6 * width)
    _linear(tensors, "out_layer", width, arguments["out_channels"])
    for index in range(arguments["num_blocks"]):
        block = f"blocks.{index}"
        tensors[f"{block}.modulation"] = torch.randn(6 * width) * 0.1
        _norm(tensors, f"{block}.norm2", width)
        _linear(tensors, f"{block}.self_attn.to_qkv", width, 3 * width)
        _linear(tensors, f"{block}.cross_attn.to_q", width, width)
        _linear(tensors, f"{block}.cross_attn.to_kv", arguments["cond_channels"], 2 * width)
        for attention in ("self_attn", "cross_attn"):
            _linear(tensors, f"{block}.{attention}.to_out", width, width)
            for name in "qk":
                tensors[f"{block}.{attention}.{name}_rms_norm.gamma"] = torch.rand(head) + 0.5
        _linear(tensors, f"{block}.mlp.mlp.0", width, hidden)
        _linear(tensors, f"{block}.mlp.mlp.2", hidden, width)
    return {name: tensor.bfloat16() for name, tensor in tensors.items()}


def voxel_tensors(arguments, splits=True):
    tensors, channels = {}, arguments["model_channels"]
    _linear(tensors, "from_latent", arguments["latent_channels"], channels[0])
    _linear(tensors, "output_layer", channels[-1], arguments["out_channels"])
    for level, depth in enumerate(arguments["num_blocks"]):
        width = channels[level]
        for index in range(depth):
            block = f"blocks.{level}.{index}"
            _norm(tensors, f"{block}.norm", width)
            _conv(tensors, f"{block}.conv", width, width, sparse=True)
            _linear(tensors, f"{block}.mlp.0", width, 4 * width)
            _linear(tensors, f"{block}.mlp.2", 4 * width, width)
        if level + 1 < len(channels):
            block = f"blocks.{level}.{depth}"
            _norm(tensors, f"{block}.norm1", width)
            _conv(tensors, f"{block}.conv1", width, 8 * channels[level + 1], sparse=True)
            _conv(tensors, f"{block}.conv2", channels[level + 1], channels[level + 1], sparse=True)
            if splits:
                _linear(tensors, f"{block}.to_subdiv", width, 8)
                # Most halves exist, and no decision is close.
                tensors[f"{block}.to_subdiv.weight"] *= 3
                tensors[f"{block}.to_subdiv.bias"] += 1
    return {name: tensor.half() for name, tensor in tensors.items()}


def structure_tensors(arguments):
    tensors, channels = {}, arguments["channels"]
    _conv(tensors, "input_layer", arguments["latent_channels"], channels[0], sparse=False)
    index = 0

    def residual(name, width):
        for i in (1, 2):
            _norm(tensors, f"{name}.norm{i}", width)
            _conv(tensors, f"{name}.conv{i}", width, width, sparse=False)

    for i in range(arguments["num_res_blocks_middle"]):
        residual(f"middle_block.{i}", channels[0])
    for level, width in enumerate(channels):
        for _ in range(arguments["num_res_blocks"]):
            residual(f"blocks.{index}", width)
            index += 1
        if level + 1 < len(channels):
            _conv(tensors, f"blocks.{index}.conv", width, 8 * channels[level + 1], sparse=False)
            index += 1
    _norm(tensors, "out_layer.0", channels[-1])
    _conv(tensors, "out_layer.2", channels[-1], arguments["out_channels"], sparse=False)
    return {
        name: tensor.half() if ".conv" in name else tensor for name, tensor in tensors.items()
    }


def dinov3_tensors(config):
    tensors, width = {}, config["hidden_size"]
    patch = config["patch_size"]
    tensors["embeddings.cls_token"] = torch.randn(1, 1, width)
    tensors["embeddings.mask_token"] = torch.zeros(1, 1, width)
    tensors["embeddings.register_tokens"] = torch.randn(1, config["num_register_tokens"], width)
    tensors["embeddings.patch_embeddings.weight"] = torch.randn(width, 3, patch, patch) / patch
    tensors["embeddings.patch_embeddings.bias"] = torch.randn(width) * 0.1
    for index in range(config["num_hidden_layers"]):
        layer = f"layer.{index}"
        for i, name in ((1, "attention"), (2, "mlp")):
            _norm(tensors, f"{layer}.norm{i}", width)
            tensors[f"{layer}.layer_scale{i}.lambda1"] = torch.rand(width) + 0.5
        for name in "qkvo":
            _linear(tensors, f"{layer}.attention.{name}_proj", width, width, bias=name != "k")
        _linear(tensors, f"{layer}.mlp.up_proj", width, config["intermediate_size"])
        _linear(tensors, f"{layer}.mlp.down_proj", config["intermediate_size"], width)
    _norm(tensors, "norm", width)
    return tensors


def write_checkpoint(path, arguments, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name + ".json").write_text(json.dumps({"args": arguments}))
    write_safetensors(path.with_name(path.name + ".safetensors"), tensors)


def write_dinov3(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(DINOV3))
    write_safetensors(directory / "model.safetensors", dinov3_tensors(DINOV3))


def write_model(weights):
    """Write all the files that the pipeline reads at resolution 512, below `weights`.

    The decoders have four levels, so that they reach the full grid as the real ones do.
    """
    write_dinov3(weights / "dinov3")
    model = weights / "model"
    flow = {**FLOW, "cond_channels": DINOV3["hidden_size"]}
    decoder = {
        **VOXELS,
        "model_channels": [32, 32, 16, 16, 8],
        "num_blocks": [1, 0, 0, 0, 0],
        "block_type": ["SparseConvNeXtBlock3d"] * 5,
        "up_block_type": ["SparseResBlockC2S3d"] * 4,
    }
    texture = {**decoder, "out_channels": 6, "pred_subdiv": False}
    structure = {**STRUCTURE, "channels": [16, 8, 8, 8], "use_fp16": False}
    checkpoints = {
        "sparse_structure_decoder": (structure, structure_tensors(structure)),
        "sparse_structure_flow_model": ({**flow, "resolution": 8}, flow_tensors(flow)),
        "shape_slat_flow_model_512": ({**flow, "resolution": 32}, flow_tensors(flow)),
        "tex_slat_flow_model_512": (
            {**flow, "resolution": 32, "in_channels": 16},
            flow_tensors({**flow, "in_channels": 16}),
        ),
        "shape_slat_decoder": (decoder, voxel_tensors(decoder)),
        "tex_slat_decoder": (texture, voxel_tensors(texture, splits=False)),
    }
    # A weak flow leaves the latent close to the noise. Then a threshold that was found
    # with other noise fills a few coarse voxels for every seed.
    for name in ("weight", "bias"):
        checkpoints["sparse_structure_flow_model"][1][f"out_layer.{name}"] *= 0.05
    for name, (arguments, tensors) in checkpoints.items():
        write_checkpoint(model / "ckpts" / name, arguments, tensors)
    name = "sparse_structure_decoder"
    arguments, tensors = checkpoints[name]
    logits = StructureDecoder(CpuOps(), model / "ckpts" / name)(torch.randn(8, 8, 8, 8))
    tensors["out_layer.2.bias"] -= logits.flatten().topk(50).values[-1]
    write_checkpoint(model / "ckpts" / name, arguments, tensors)
    sampler = {
        "name": "FlowEulerGuidanceIntervalSampler",
        "args": {"sigma_min": 1e-5},
        "params": {
            "steps": 2, "guidance_strength": 7.5, "guidance_rescale": 0.7,
            "guidance_interval": [0.6, 1.0], "rescale_t": 5.0,
        },
    }
    normalization = {"mean": [0.1] * 8, "std": [1.5] * 8}
    (model / "pipeline.json").write_text(json.dumps({"args": {
        "models": {name: f"ckpts/{name}" for name in checkpoints},
        "sparse_structure_sampler": sampler,
        "shape_slat_sampler": sampler,
        "tex_slat_sampler": sampler,
        "shape_slat_normalization": normalization,
        "tex_slat_normalization": normalization,
    }}))
