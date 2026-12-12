def _meshharbor_load_flow(model, checkpoint_path, *, verbose, streaming, target_dtype=None):
    """Materialize the four pinned DiT checkpoints without per-tensor host copies."""
    import mlx.core as mx
    from pixalmlx.weight_loader import _remap_key

    # The pinned loader rounds even float32 checkpoint tensors to float16
    # *before* upcasting structure weights. Skipping that round trip changes CFG.
    if not streaming or verbose:
        raise ValueError("Unexpected Pixal3D flow loader configuration")
    weights = {}
    lazy = mx.load(checkpoint_path)
    for name in sorted(lazy):
        tensor = lazy.pop(name)
        if name == "rope_phases":  # Computed by the model, not a parameter.
            continue
        key = _remap_key(name)
        if key in weights or tensor.ndim not in (1, 2) or tensor.dtype not in (
            mx.float16, mx.bfloat16, mx.float32
        ):
            raise ValueError(f"Unexpected Pixal3D flow weight: {name}")
        weights[key] = tensor.astype(mx.float16).astype(target_dtype or mx.float16)
    # Strict validation checks all names and shapes before evaluating the graph.
    model.load_weights(list(weights.items()), strict=True)
    # mx.load is lazy. Bound the live conversion buffers rather than evaluating
    # a second, checkpoint-sized copy. A single large matrix is never split.
    batch = []
    size = 0
    for tensor in weights.values():
        if batch and size + tensor.nbytes > 32 * 1024 ** 2:
            mx.eval(batch)
            batch = []
            size = 0
        batch.append(tensor)
        size += tensor.nbytes
    if batch:
        mx.eval(batch)
