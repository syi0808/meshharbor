"""Array operations of the models in PyTorch."""

import gc

import torch
import torch.nn.functional as F

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class TorchOps:
    name = "torch"
    # Bytes of gathered neighbors that a sparse convolution holds at once.
    conv_budget = 1 << 29

    def __init__(self, device):
        self.device = torch.device(device)

    def load(self, path):
        from safetensors.torch import load_file

        return load_file(path, device=str(self.device))

    def from_torch(self, tensor):
        return tensor.to(self.device)

    def to_torch(self, x):
        return x

    def cast(self, x, dtype):
        return x.to(DTYPES[dtype])

    def compile(self, function):
        return function

    def finish(self, x):
        """Compute pending work now. PyTorch has none."""

    def release(self):
        # Compiled networks refer to themselves, so counting references does not free them.
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def linear(self, x, weight, bias=None):
        return F.linear(x, weight, bias)

    def layer_norm(self, x, eps, weight=None, bias=None):
        return F.layer_norm(x.float(), x.shape[-1:], weight, bias, eps).to(x.dtype)

    def rms_norm(self, x, gamma):
        scale = x.shape[-1] ** 0.5
        return (F.normalize(x.float(), dim=-1) * gamma * scale).to(x.dtype)

    def silu(self, x):
        return F.silu(x)

    def gelu(self, x, approximate):
        return F.gelu(x, approximate="tanh" if approximate else "none")

    def split(self, x, parts):
        return x.chunk(parts, dim=-1)

    def concatenate(self, parts, axis):
        return torch.cat(parts, dim=axis)

    def permute(self, x, axes):
        return x.permute(*axes)

    def repeat(self, x, times):
        """Repeat every channel `times` times in place."""
        return x.repeat_interleave(times, dim=-1)

    def rotate(self, x, cos, sin, interleaved):
        """Turn pairs of channels by an angle per token.

        A pair is two neighbors if `interleaved`, or else the same place in the
        two halves of the channels.
        """
        axis = -1 if interleaved else -2
        shape = (-1, 2) if interleaved else (2, -1)
        real, imaginary = x.float().unflatten(-1, shape).unbind(axis)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        turned = [real * cos - imaginary * sin, real * sin + imaginary * cos]
        return torch.stack(turned, dim=axis).flatten(-2).to(x.dtype)

    def attention(self, q, k, v):
        """Attention between sets of tokens with the shape (tokens, heads, channels)."""
        q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1).flatten(1)

    def conv3d(self, x, weight, bias):
        """Dense 3x3x3 convolution of a volume with its channels last."""
        x = F.conv3d(x.permute(3, 0, 1, 2).unsqueeze(0), weight, bias, padding=1)
        return x[0].permute(1, 2, 3, 0)

    def sparse_conv(self, x, neighbors, weight, bias):
        """3x3x3 convolution over the voxels that exist.

        `neighbors` lists the rows of the 27 voxels around each one, with
        `len(x)` for those that are missing. They count as zero.
        """
        width = 27 * x.shape[1]
        weight = weight.reshape(-1, width)
        padded = torch.cat([x, x.new_zeros(1, x.shape[1])])
        rows = max(1, self.conv_budget // (width * x.element_size()))
        result = x.new_empty(len(x), len(weight))
        for start in range(0, len(x), rows):
            part = neighbors[start : start + rows]
            gathered = padded[part].reshape(len(part), width)
            result[start : start + rows] = F.linear(gathered, weight, bias)
        return result
