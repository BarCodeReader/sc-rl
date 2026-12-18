"""Environment and hardware diagnostic utility for sc-rl (Linux 8xH100 & macOS dev)."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
from pathlib import Path


def _check_module(name: str) -> str:
    return "installed" if importlib.util.find_spec(name) is not None else "missing"


def _check_sc2_install() -> list[str]:
    repo_root = Path(__file__).resolve().parents[1]
    storage_root = Path(os.environ.get("SC_RL_STORAGE", str(repo_root / "data")))
    candidates = [
        os.environ.get("SC2PATH", ""),
        str(storage_root / "sc2" / "StarCraftII"),
        str(repo_root / "data" / "sc2" / "StarCraftII"),
        str(Path.home() / "StarCraftII"),
        "/opt/StarCraftII",
        "/Applications/StarCraft II",
    ]
    seen: list[str] = []
    for p in candidates:
        if p and Path(p).exists() and p not in seen:
            seen.append(p)
    return seen


def _get_ram_gib() -> str:
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return f"{total_bytes / (1024**3):.1f} GiB"
    return "unknown"


def main() -> None:
    print("=== sc-rl Node Environment Check ===")
    print(f"OS / Arch   : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python      : {platform.python_version()}")
    print(f"CPU Cores   : {os.cpu_count()}")
    print(f"System RAM  : {_get_ram_gib()}")

    usage = shutil.disk_usage("/")
    print(f"Disk Free   : {usage.free / (1024**3):.1f} GiB")

    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        print(f"PyTorch     : {torch.__version__} (CUDA={cuda_avail}, MPS={mps_avail})")
        if cuda_avail:
            count = torch.cuda.device_count()
            names = [torch.cuda.get_device_name(i) for i in range(count)]
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"CUDA GPUs   : {count}x {names[0]} ({vram:.1f} GiB each)")
    except ImportError:
        print("PyTorch     : missing")

    for mod in ("pysc2", "smacv2", "sc2", "jax", "jaxmarl", "ray", "zmq", "gymnasium"):
        print(f"Module {mod:<10}: {_check_module(mod)}")

    sc2_paths = _check_sc2_install()
    print(f"SC2PATH     : {sc2_paths if sc2_paths else 'not found'}")


if __name__ == "__main__":
    main()
