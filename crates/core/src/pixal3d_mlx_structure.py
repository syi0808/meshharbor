class _MeshHarborStructure:
    """Exchange only a packed 32³ occupancy mask with this engine's last job."""

    def __init__(self, args, sampler, camera, conditioning, weights_dir, version):
        import hashlib
        import json
        import numpy as np
        from pathlib import Path

        self.directory = Path(args.output).parent
        self.key = None
        if args.feature_cache_mb == 0:
            return

        def stamp(path):
            resolved = path.resolve()
            stat = resolved.stat()
            return (str(resolved), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

        # Use the actual projected DINO features (including preprocessing) and
        # effective sampler, not an asset name or the unexpanded REST request.
        # Changes to later stages intentionally do not participate in this key.
        try:
            checkpoints = [stamp(Path(weights_dir) / name) for name in (
                "ss_flow_img_dit_1_3B_64_bf16.safetensors",
                "ss_dec_conv3d_16l8_fp16.safetensors",
            )]
        except OSError:
            return  # Let the original loading path diagnose missing weights.
        settings = (version, args.seed, camera, sampler, args.ss_precision, args.quantize,
                    args.conditioning_cache_mb, args.ffn_chunk_size, args.compile_step,
                    args.compile_transformer, checkpoints)
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
        for name in ("global", "proj"):
            feature = conditioning[name]
            digest.update(str((feature.shape, feature.dtype)).encode())
            digest.update(np.asarray(feature, dtype=np.float32).tobytes())
        self.key = digest.digest()

    def read(self):
        import hashlib
        import numpy as np

        if self.key is None:
            return None
        try:
            with (self.directory / "structure.previous").open("rb") as stream:
                data = stream.read(4096 + 32 + 1)
        except OSError:
            return None
        tag, mask = data[:32], data[32:]
        if len(mask) != 4096 or tag != hashlib.sha256(self.key + mask).digest() or not any(mask):
            return None
        return np.argwhere(np.unpackbits(np.frombuffer(mask, dtype=np.uint8)).reshape(32, 32, 32))

    def save(self, occupancy):
        import hashlib
        import numpy as np

        if self.key is None or occupancy.shape != (32, 32, 32) or not occupancy.any():
            return
        mask = np.packbits(occupancy).tobytes()
        try:
            with (self.directory / "structure.next").open("xb") as stream:
                stream.write(hashlib.sha256(self.key + mask).digest() + mask)
        except OSError:
            pass  # Cache publication must not prevent generation.
