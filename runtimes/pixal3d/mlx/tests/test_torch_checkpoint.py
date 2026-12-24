"""Reading PyTorch checkpoints without PyTorch. The fixtures follow torch.save's format."""

import collections
import io
import pickle
import zipfile

import numpy as np
import pytest

from pixalmlx.torch_checkpoint import load_state_dict


class Storage:
    def __init__(self, kind, key, count):
        self.reference = ("storage", kind, key, "cpu", count)


class Global:
    """Pickles as a reference to module.name, which need not exist."""

    def __init__(self, module, name):
        self.module, self.name = module, name


class Call:
    def __init__(self, function, *arguments):
        self.function, self.arguments = function, arguments


class Writer(pickle._Pickler):
    def persistent_id(self, value):
        return value.reference if isinstance(value, Storage) else None

    def save(self, value, *args, **options):
        if isinstance(value, Global):
            self.write(b"c" + f"{value.module}\n{value.name}\n".encode())
        elif isinstance(value, Call):
            self.save(value.function)
            self.save(value.arguments)
            self.write(b"R")
        else:
            super().save(value, *args, **options)


def tensor(kind, key, count, offset, shape, strides):
    return Call(Global("torch._utils", "_rebuild_tensor_v2"), Storage(Global("torch", kind), key, count),
                offset, shape, strides, False, collections.OrderedDict())


def write(path, state, storages, byteorder=b"little"):
    stream = io.BytesIO()
    Writer(stream, protocol=2).dump(state)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model/data.pkl", stream.getvalue())
        archive.writestr("model/byteorder", byteorder)
        for key, values in storages.items():
            archive.writestr(f"model/data/{key}", values.tobytes())
    return path


def test_views_share_one_storage_and_keep_offset_strides_and_type(tmp_path):
    values = np.arange(12, dtype=np.float32)
    half = np.array([1.5], dtype=np.float16)
    path = write(tmp_path / "a.pth", {"model": {
        "rows": tensor("FloatStorage", "0", 12, 0, (3, 4), (4, 1)),
        "transposed": tensor("FloatStorage", "0", 12, 2, (2, 3), (1, 4)),
        "scalar": tensor("HalfStorage", "1", 1, 0, (), ()),
    }}, {"0": values, "1": half})
    state = load_state_dict(path)
    np.testing.assert_array_equal(state["rows"], values.reshape(3, 4))
    np.testing.assert_array_equal(state["transposed"], values.reshape(3, 4)[:, 2:].T)
    assert state["scalar"].shape == () and state["scalar"].dtype == np.float16


@pytest.mark.parametrize("state", [
    {"a": Call(Global("os", "getcwd"))},
    {"a": Call(Global("builtins", "eval"), "1")},
    {"a": tensor("FloatStorage", "0", 4, 1, (2, 2), (2, 1))},
    {"a": tensor("FloatStorage", "0", 8, 0, (8,), (1,))},
    {"a": tensor("FloatStorage", "0", 4, 0, (2,), (-1,))},
])
def test_code_and_reads_outside_a_storage_are_refused(tmp_path, state):
    path = write(tmp_path / "a.pth", state, {"0": np.zeros(4, dtype=np.float32)})
    with pytest.raises(pickle.UnpicklingError):
        load_state_dict(path)


def test_other_contents_are_refused(tmp_path):
    with pytest.raises(ValueError, match="no tensor dictionary"):
        load_state_dict(write(tmp_path / "a.pth", {"epoch": 3}, {}))
    with pytest.raises(ValueError, match="little-endian"):
        load_state_dict(write(tmp_path / "a.pth", {}, {}, byteorder=b"big"))
    with zipfile.ZipFile(tmp_path / "b.pth", "w") as archive:
        archive.writestr("readme", "text")
    with pytest.raises(ValueError, match="Not a PyTorch checkpoint"):
        load_state_dict(tmp_path / "b.pth")
