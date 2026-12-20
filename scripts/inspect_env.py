"""Capture a non-sensitive baseline of this training instance."""
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import torch


def run(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


root = Path(__file__).resolve().parents[1]
packages = ("torch", "torchvision", "transformers", "huggingface-hub", "peft",
            "trl", "accelerate", "safetensors", "qwen-vl-utils", "requests")
info = {
    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    "os": platform.freedesktop_os_release()["PRETTY_NAME"],
    "kernel": platform.release(),
    "python": platform.python_version(),
    "executable": os.sys.executable,
    "packages": {key: version(key) for key in packages},
    "gpu": run("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
               "--format=csv"),
    "nvcc": run("nvcc", "--version").splitlines()[-2],
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "bf16_supported": torch.cuda.is_bf16_supported(),
    "cpus": len(os.sched_getaffinity(0)),
    "cores": len({row for row in run("lscpu", "-p=SOCKET,CORE").splitlines()
                  if not row.startswith("#")}),
    "ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
    "shm_bytes": shutil.disk_usage("/dev/shm").total,
    "project": str(root),
    "disk": run("df", "-h", str(root)),
}
print(json.dumps(info, indent=2))
