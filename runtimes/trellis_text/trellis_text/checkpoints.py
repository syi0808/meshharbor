"""The files of a TRELLIS Text Large weights directory."""

import json

CHECKPOINTS = {
    "structure_flow": ("model/ckpts/ss_flow_txt_dit_L_16l8_fp16", "SparseStructureFlowModel"),
    "structure_decoder": ("decoders/ckpts/ss_dec_conv3d_16l8_fp16", "SparseStructureDecoder"),
    "latent_flow": ("model/ckpts/slat_flow_txt_dit_L_64l8p2_fp16", "SLatFlowModel"),
    "mesh_decoder": ("decoders/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16", "SLatMeshDecoder"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def missing_files(weights):
    paths = ["model/pipeline.json", "clip/config.json", "clip/tokenizer.json",
             "clip/tokenizer_config.json", "clip/model.safetensors"]
    paths += [base + suffix for base, _ in CHECKPOINTS.values() for suffix in (".json", ".safetensors")]
    return [path for path in paths if not (weights / path).is_file()]


def pipeline_settings(weights):
    config = read_json(weights / "model/pipeline.json")
    if config["name"] != "TrellisTextTo3DPipeline":
        raise ValueError("Unexpected TRELLIS text pipeline configuration.")
    return config["args"]


def component(weights, name):
    """Constructor arguments and safetensors path of one model."""
    base, expected = CHECKPOINTS[name]
    config = read_json(weights / f"{base}.json")
    # Upstream's "Elastic" classes only add training code.
    if config["name"].removeprefix("Elastic") != expected:
        raise ValueError(f"Unexpected TRELLIS component: {config['name']} instead of {expected}.")
    return config["args"], weights / f"{base}.safetensors"


def clip(weights):
    return read_json(weights / "clip/config.json")["text_config"], weights / "clip/model.safetensors"
