"""One model at a time on the device, and a report of time and memory per stage."""

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import threading
import time

import psutil
import torch

from .weights import load_model


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def release(device):
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


class Runtime:
    def __init__(self, directory, device, identity):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.report = {"schema": "pixalcuda.runtime.v1", "status": "running", "identity": identity,
                       "device": str(self.device), "postprocess_device": "cpu", "torch": torch.__version__,
                       "stages": [], "memory_limit_is_hard": False}
        if self.device.type == "cuda":
            self.report.update(gpu=torch.cuda.get_device_name(self.device), capability=list(torch.cuda.get_device_capability(self.device)))
        self.write_report()

    def write_report(self):
        atomic_json(self.directory / "report.json", self.report)

    @contextmanager
    def recording(self):
        """Leave a report of the failure when anything inside raises."""
        try:
            yield self
        except BaseException as error:
            self.report.update(status="failed", error=f"{type(error).__name__}: {error}")
            self.write_report()
            raise

    @contextmanager
    def stage(self, name):
        release(self.device)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        process = psutil.Process()
        record = {"name": name, "peak_sampled_rss_bytes": process.memory_info().rss}
        finished = threading.Event()

        def monitor():
            while not finished.wait(0.1):
                record["peak_sampled_rss_bytes"] = max(record["peak_sampled_rss_bytes"], process.memory_info().rss)

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        started = time.perf_counter()
        print(f"\n=== {name} ===", flush=True)
        try:
            yield
            if cuda:
                torch.cuda.synchronize(self.device)
            record["status"] = "complete"
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            finished.set()
            thread.join()
            record["elapsed_seconds"] = time.perf_counter() - started
            record["peak_sampled_rss_bytes"] = max(record["peak_sampled_rss_bytes"], process.memory_info().rss)
            if cuda:
                record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
            self.report["stages"].append(record)
            self.write_report()

    def run_model(self, factory, path, callback, dtype=torch.float32, ignored=()):
        """Load a model, use it once, and give its memory back."""
        model = load_model(factory, path, self.device, dtype, ignored)
        try:
            return callback(model)
        finally:
            del model
            release(self.device)
