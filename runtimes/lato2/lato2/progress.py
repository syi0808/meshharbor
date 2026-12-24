"""Progress and log lines that the engine reads from the worker's output."""

import time


def stage(name):
    print(f"=== {name} ===", flush=True)


def progress(done, total):
    print(f"=== progress {done}/{total} ===", flush=True)


def log(level, message):
    """`level` is I, W or E. The engine shows the last error, or else the last warning."""
    print(f"[{level}|{time.strftime('%H:%M:%S')}|lato2] {' '.join(str(message).split())}", flush=True)
