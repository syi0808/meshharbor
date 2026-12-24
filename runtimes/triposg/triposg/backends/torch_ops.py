"""Array operations of the models in PyTorch."""

import gc

import torch
import torch.nn.functional as F

DTYPES = {"float32": torch.float32, "float16": torch.float16}


class TorchOps:
    # Points whose value is computed at once.
    points = 1 << 16

    def __init__(self, device):
        self.device = torch.device(device)

    def load(self, path):
        from safetensors.torch import load_file

        # `cast` moves each tensor, so the GPU never holds a network in float32.
        return load_file(path)

    def array(self, values):
        return torch.from_numpy(values).to(self.device)

    def numpy(self, x):
        return x.cpu().numpy()

    def cast(self, x, dtype):
        return x.to(self.device, DTYPES[dtype])

    def compile(self, function):
        return function

    def finish(self, *arrays):
        """Compute pending work now. PyTorch has none."""

    def release(self):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def linear(self, x, weight, bias=None):
        return F.linear(x, weight, bias)

    def layer_norm(self, x, weight, bias, eps):
        return F.layer_norm(x.float(), x.shape[-1:], weight, bias, eps).to(x.dtype)

    def rms_norm(self, x, weight, eps):
        full = x.float()
        size = full.square().mean(dim=-1, keepdim=True).add(eps).rsqrt()
        return (full * size * weight).to(x.dtype)

    def gelu(self, x):
        return F.gelu(x)

    def split(self, x, parts):
        return x.chunk(parts, dim=-1)

    def concatenate(self, parts, axis):
        return torch.cat(parts, dim=axis)

    def waves(self, angles):
        """Sines, then cosines."""
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    def attention(self, q, k, v):
        """Attention between tokens with the shape (batch, tokens, heads, channels)."""
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
