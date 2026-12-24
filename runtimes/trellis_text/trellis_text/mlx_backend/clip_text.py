"""The CLIP text encoder, with the parameter names of a transformers checkpoint.

Adapted from amirhossein-razlighi/mlx_diffuser (CC0-1.0).
"""

import mlx.core as mx
import mlx.nn as nn


class CLIPAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(width, width) for _ in range(4))

    def __call__(self, x):
        batch, length, width = x.shape
        q, k, v = (layer(x).reshape(batch, length, self.heads, -1).swapaxes(1, 2)
                   for layer in (self.q_proj, self.k_proj, self.v_proj))
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask="causal")
        return self.out_proj(h.swapaxes(1, 2).reshape(batch, length, width))


class CLIPMLP(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def __call__(self, x):
        x = self.fc1(x)
        return self.fc2(x * mx.sigmoid(1.702 * x))


class CLIPLayer(nn.Module):
    def __init__(self, width, heads, hidden, eps):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(width, eps=eps)
        self.self_attn = CLIPAttention(width, heads)
        self.layer_norm2 = nn.LayerNorm(width, eps=eps)
        self.mlp = CLIPMLP(width, hidden)

    def __call__(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class CLIPTextEncoder(nn.Module):
    """Returns the normalized last hidden state of every token."""

    def __init__(self, config):
        super().__init__()
        if config["hidden_act"] != "quick_gelu":
            raise ValueError(f"Unsupported CLIP activation: {config['hidden_act']}.")
        width = config["hidden_size"]
        self.text_model = {
            "embeddings": {
                "token_embedding": nn.Embedding(config["vocab_size"], width),
                "position_embedding": nn.Embedding(config["max_position_embeddings"], width),
            },
            "encoder": {"layers": [
                CLIPLayer(width, config["num_attention_heads"], config["intermediate_size"],
                          config["layer_norm_eps"])
                for _ in range(config["num_hidden_layers"])]},
            "final_layer_norm": nn.LayerNorm(width, eps=config["layer_norm_eps"]),
        }

    def __call__(self, token_ids):
        embeddings = self.text_model["embeddings"]
        x = embeddings["token_embedding"](token_ids)
        x = x + embeddings["position_embedding"].weight[:token_ids.shape[1]]
        for layer in self.text_model["encoder"]["layers"]:
            x = layer(x)
        return self.text_model["final_layer_norm"](x)
