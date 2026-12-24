"""Read the published checkpoint into the parameter names of our modules."""

from geosam2.torch_checkpoint import load_state_dict

RENAMED = ((".trunk.", "."), (".neck.convs.", ".convs."), (".conv.", "."), (".patch_embed.proj.", ".patch_embed."))
# Only used by a variant of the network that the published settings turn off.
UNUSED = ("no_mem_pos_enc",)


def merge_adapters(state):
    """Add the LoRA adapters to the query and value weights that they were trained for."""
    merged = {}
    for name, value in state.items():
        prefix, found, part = name.partition(".attn.qkv.")
        if not found:
            merged[name] = value
        elif part.startswith("qkv."):
            if part == "qkv.weight":
                value = value.copy()
                query, change = [
                    state[f"{prefix}{found}linear_b_{which}.weight"] @ state[f"{prefix}{found}linear_a_{which}.weight"]
                    for which in "qv"
                ]
                value[:len(query)] += query
                value[-len(change):] += change
            merged[f"{prefix}{found}{part.removeprefix('qkv.')}"] = value
    return merged


def load(path):
    state = {}
    for name, value in merge_adapters(load_state_dict(path)).items():
        for old, new in RENAMED:
            name = name.replace(old, new)
        if name not in UNUSED:
            state[name] = value
    return state
