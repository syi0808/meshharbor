"""Read tensors from a PyTorch checkpoint without installing PyTorch.

`torch.save` writes a ZIP archive: a pickle that describes the tensors, and one
uncompressed file of raw little-endian numbers per storage. Only the names that a
plain state dictionary needs can be unpickled, so a checkpoint cannot run code.
"""

import collections
import math
import pickle
import zipfile

import numpy as np

_DTYPES = {
    "DoubleStorage": np.float64, "FloatStorage": np.float32, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


def _rebuild_tensor(storage, offset, shape, strides, *_metadata):
    count = math.prod(shape)
    if count:
        last = offset + sum((size - 1) * stride for size, stride in zip(shape, strides, strict=True))
        if offset < 0 or min(strides, default=0) < 0 or last >= len(storage):
            raise pickle.UnpicklingError("A tensor is outside its storage")
    return np.lib.stride_tricks.as_strided(
        storage[offset:], shape, [stride * storage.itemsize for stride in strides]).copy()


class _Unpickler(pickle.Unpickler):
    def __init__(self, stream, read_storage):
        super().__init__(stream)
        self.read_storage = read_storage

    def find_class(self, module, name):
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return lambda tensor, *_metadata: tensor
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"Unexpected object in a weights file: {module}.{name}")

    def persistent_load(self, reference):
        kind, dtype, key, _device, count = reference
        if kind != "storage":
            raise pickle.UnpicklingError("Unexpected reference in a weights file")
        return self.read_storage(dtype, key, count)


def load_state_dict(path):
    """Return {name: array} from a checkpoint, or from its "model" entry."""
    with zipfile.ZipFile(path) as archive:
        pickles = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise ValueError(f"Not a PyTorch checkpoint: {path}")
        root = pickles[0].removesuffix("data.pkl")
        if root + "byteorder" in archive.namelist() and archive.read(root + "byteorder") != b"little":
            raise ValueError("Only little-endian checkpoints are supported")
        storages = {}

        def read_storage(dtype, key, count):
            if key not in storages:
                storages[key] = np.frombuffer(archive.read(f"{root}data/{key}"), dtype=dtype)
            if len(storages[key]) < count:
                raise pickle.UnpicklingError("A storage is truncated")
            return storages[key]

        with archive.open(pickles[0]) as stream:
            state = _Unpickler(stream, read_storage).load()
    state = state.get("model", state) if isinstance(state, dict) else state
    if not isinstance(state, dict) or not state or not all(isinstance(value, np.ndarray) for value in state.values()):
        raise ValueError(f"The checkpoint has no tensor dictionary: {path}")
    return dict(state)
