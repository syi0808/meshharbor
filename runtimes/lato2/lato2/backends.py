"""Where the models run. Everything else is shared."""

import contextlib

import torch


class TorchBackend:
    """PyTorch on one device, in the precision that LATO.2 was published with."""

    def __init__(self, device="cuda"):
        self.device = torch.device(device)

    def place(self, model):
        return model.to(self.device)

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16)

    def release(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class MlxBackend:
    """PyTorch on the CPU, with the heavy layers in FP16 on Metal."""

    def __init__(self):
        from . import mlx_backend

        mlx_backend.prepare()
        self._convert = mlx_backend.convert
        self.device = torch.device("cpu")
        # Metal does the heavy work. More threads only compete with it.
        torch.set_num_threads(4)

    def place(self, model):
        return self._convert(model)

    def autocast(self):
        return contextlib.nullcontext()

    def release(self):
        import mlx.core as mx

        mx.clear_cache()


def create(name):
    if name == "mlx":
        return MlxBackend()
    if not torch.cuda.is_available():
        raise RuntimeError("LATO.2 requires CUDA-enabled PyTorch and an NVIDIA GPU.")
    return TorchBackend()
