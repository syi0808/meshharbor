"""Reuse of the samples of the previous generation from the same image.

The engine keeps one chain of records: structure, LR shape, HR shape, texture.
It writes them beside the output as `<stage>.previous`, and takes the new ones
from `<stage>.next`. A record is used only if its tag matches all of its inputs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def _checkpoint_stamp(path):
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return (str(resolved), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _sample_key(settings, conditioning, coords=None):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    if coords is not None:
        digest.update(str((coords.shape, coords.dtype)).encode())
        digest.update(np.ascontiguousarray(coords))
    # Hash the actual projected inputs. Negative conditioning is always
    # zeros_like these same arrays.
    for name in ("global", "proj"):
        feature = conditioning[name]
        digest.update(str((feature.shape, feature.dtype)).encode())
        digest.update(np.ascontiguousarray(feature, dtype=np.float32))
    return digest.digest()


class _Sample:
    """One record of a bounded, dependency-ordered chain, never a model file."""

    def __init__(self, directory, stage, size, budget):
        self.directory = directory
        self.stage = stage
        self.size = size
        self.remaining = budget - size - 32
        self.key = self.tag = None
        self.hit = False

    def _read(self):
        if self.key is None:
            return None
        try:
            with (self.directory / (self.stage + ".previous")).open("rb") as stream:
                data = stream.read(self.size + 32 + 1)
        except OSError:
            return None
        tag, payload = data[:32], data[32:]
        if len(payload) != self.size or tag != hashlib.sha256(self.key + payload).digest():
            return None
        if not self._valid(payload):
            return None
        self.tag = tag
        self.hit = True
        return payload

    def _save(self, payload):
        if len(payload) != self.size or not self._valid(payload):
            return
        tag = hashlib.sha256(self.key + payload).digest()
        try:
            with (self.directory / (self.stage + ".next")).open("xb") as stream:
                stream.write(tag + payload)
            self.tag = tag
        except OSError:
            pass  # Cache publication must not prevent generation.


class StructureSample(_Sample):
    """A packed 32³ occupancy mask, the root of the sampling chain."""

    def __init__(self, args, sampler, camera, conditioning, checkpoints, version):
        super().__init__(Path(args.output).parent, "structure", 4096, int(args.feature_cache_mb * 1024 ** 2))
        if self.remaining < 0:
            return
        try:
            stamps = [_checkpoint_stamp(path) for path in checkpoints]
        except OSError:
            return  # Let the loading path diagnose missing weights.
        settings = (version, args.seed, camera, sampler, args.ss_precision, args.quantize,
                    args.conditioning_cache_mb, args.ffn_chunk_size, args.compile_step,
                    args.compile_transformer, stamps)
        self.key = _sample_key(settings, conditioning)

    def _valid(self, mask):
        return any(mask)

    def read(self):
        mask = self._read()
        if mask is None:
            return None
        return np.argwhere(np.unpackbits(np.frombuffer(mask, dtype=np.uint8)).reshape(32, 32, 32))

    def save(self, occupancy):
        if self.key is not None and occupancy.shape == (32, 32, 32):
            self._save(np.packbits(occupancy).tobytes())


class LatentSample(_Sample):
    """Cache denormalized FP32 SLat rows. Never restore coordinates or skip their budget check."""

    def __init__(self, args, stage, checkpoint, parent, sampler, coords, conditioning):
        self.shape = (len(coords), 32)
        super().__init__(parent.directory, stage, len(coords) * 32 * 4, parent.remaining)
        if parent.tag is None or self.remaining < 0 or not 1 <= len(coords) <= 32 ** 3:
            return
        try:
            stamp = _checkpoint_stamp(checkpoint)
        except OSError:
            return
        # Parent tags cover both effective settings and output bits, including
        # the HR shape fed to texture. A recomputed parent starts a new suffix.
        settings = (parent.tag.hex(), stage, stamp, sampler, getattr(args, stage + "_steps"),
                    args.slat_precision)
        self.key = _sample_key(settings, conditioning, coords)
        self.parent_hit = parent.hit

    def _valid(self, payload):
        return np.isfinite(np.frombuffer(payload, dtype=np.float32)).all()

    def read(self):
        if self.key is None or not self.parent_hit:
            return None
        payload = self._read()
        if payload is not None:
            return np.frombuffer(payload, dtype=np.float32).reshape(self.shape)

    def save(self, latent):
        if self.key is None or latent.shape != self.shape:
            return
        array = np.asarray(latent)
        if array.dtype == np.float32:
            self._save(array.tobytes())
