"""Best-effort resource observations for one exclusive SLEEP worker cycle.

Sampling does not initialize accelerators, reset allocator statistics, or impose
admission limits. Observed maxima can miss allocations between samples.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
import sys
import threading
import time


def sample_resources() -> dict:
    values = {}
    try:
        # Linux current RSS, not getrusage's process-lifetime high-water mark.
        with open("/proc/self/statm") as f:
            values["host_rss_bytes"] = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        try:
            import psutil
            values["host_rss_bytes"] = psutil.Process().memory_info().rss
        except (ImportError, OSError, AttributeError):
            pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                # Sum all devices already used by this process. memory_stats does
                # not establish a new CUDA context on unused devices.
                stats = [torch.cuda.memory_stats(i) for i in range(torch.cuda.device_count())]
                values["cuda_allocated_bytes"] = sum(s.get("allocated_bytes.all.current", 0) for s in stats)
                values["cuda_reserved_bytes"] = sum(s.get("reserved_bytes.all.current", 0) for s in stats)
        except Exception:
            pass
        # Query MPS only once a worker has actually selected that device. Merely
        # importing torch on a Mac must not initialize its Metal runtime here.
        training = sys.modules.get("training")
        state = getattr(training, "STATE", None)
        if getattr(state, "device", None) == "mps" and getattr(state, "model", None) is not None:
            try:
                values["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
                values["mps_driver_bytes"] = torch.mps.driver_allocated_memory()
            except Exception:
                pass
    return values


class CycleResources:
    def __init__(self, *, sample=sample_resources, interval=0.1):
        self.sample = sample
        self.interval = interval
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.started = None
        self.stages = {}
        self.maxima = {}
        self.samples = 0
        self.errors = 0

    def observe(self):
        try:
            values = self.sample()
            if any(type(v) is not int or v < 0 for v in values.values()):
                raise ValueError("resource samples must be nonnegative byte counts")
            with self.lock:
                self.samples += 1
                for name, value in values.items():
                    self.maxima[name] = max(self.maxima.get(name, 0), value)
        except Exception:
            with self.lock:
                self.errors += 1

    def start(self):
        self.started = time.monotonic()
        self.observe()
        def collect():
            while not self.stop.wait(self.interval):
                self.observe()
        self.thread = threading.Thread(target=collect, name="sleep-resources", daemon=True)
        self.thread.start()
        return self

    @contextmanager
    def stage(self, name):
        start = time.monotonic()
        self.observe()
        try:
            yield
        finally:
            self.observe()
            self.stages[name] = self.stages.get(name, 0.0) + time.monotonic() - start

    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.observe()
        return {"wall_seconds": time.monotonic() - self.started,
                "stage_seconds": dict(self.stages),
                "observed_max_bytes": dict(self.maxima),
                "samples": self.samples, "sample_errors": self.errors,
                "sample_interval_seconds": self.interval,
                "measurement": "sampled_process_usage_not_guaranteed_peak",
                "scope": "worker_process_including_existing_allocations; export_subprocesses_excluded"}
