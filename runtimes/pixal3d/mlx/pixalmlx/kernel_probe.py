"""First-use check for an optional Metal kernel."""

import sys

_reported = set()


def probe(kernel, attempt):
    """Return attempt()'s result, or False after reporting why the kernel is off.

    attempt() returns something true only if the kernel matched its reference.
    MLX raises RuntimeError when Metal rejects the source, and ValueError for
    an invalid dispatch, such as a threadgroup above the device limit.
    """
    try:
        result = attempt()
        if result:
            return result
        reason = "its output differs from the reference"
    except (RuntimeError, ValueError) as failure:
        # Metal compiler messages span several lines. Keep the start on one line.
        reason = " ".join(str(failure).split())[:300] or type(failure).__name__
    line = f"MeshHarbor: {kernel} disabled, using the slower reference path: {reason}"
    # Layers of one model fail in the same way. Say so once.
    if line not in _reported:
        _reported.add(line)
        print(line, file=sys.stderr, flush=True)
    return False
