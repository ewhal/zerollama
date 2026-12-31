"""Best-effort runtime provenance without importing or initializing ML backends."""
from importlib import metadata
import os
import platform
import sys


def runtime_environment():
    result = {"version": 1, "python": platform.python_version(),
              "system": platform.system(), "machine": platform.machine(),
              "packages": {}, "thread_environment": {}, "unavailable": []}
    for package in ("torch", "transformers", "peft", "accelerate", "datasets", "numpy"):
        try:
            result["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result["packages"][package] = None
        except Exception:
            result["unavailable"].append(package)
    # Never dump the full environment: it may contain credentials or private paths.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        if key in os.environ:
            result["thread_environment"][key] = os.environ[key]
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            result["torch"] = {"version": str(torch.__version__),
                "hip": torch.version.hip, "cuda": torch.version.cuda,
                "num_threads": torch.get_num_threads(),
                "num_interop_threads": torch.get_num_interop_threads()}
            if torch.cuda.is_initialized():
                device = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(device)
                result["torch"]["current_device"] = {"index": device,
                    "name": props.name, "total_memory_bytes": props.total_memory}
        except Exception:
            result["unavailable"].append("torch_runtime")
    return result
