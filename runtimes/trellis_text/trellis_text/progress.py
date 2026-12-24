"""Progress lines that the engine reads from the worker's output."""


def stage(name):
    print(f"=== {name} ===", flush=True)


def progress(done, total):
    print(f"=== progress {done}/{total} ===", flush=True)
