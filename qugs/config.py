"""Paths, dataset constants, Colab detection, seeds and the environment report."""

from __future__ import annotations

import os
import platform
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
IN_COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
DRIVE = Path("/content/drive/MyDrive")
DRIVE_MOUNTED = IN_COLAB and DRIVE.exists()


def _path(env_name: str, default: Path) -> Path:
    return Path(os.environ.get(env_name) or default)


if IN_COLAB:
    # The raw text (5.6 GB) stays on Colab's own disk. The cache, runs and results
    # go to Drive so they survive a disconnect.
    _keep = DRIVE / "qugs" if DRIVE_MOUNTED else ROOT
    RAW_DIR = _path("QUGS_RAW_DIR", Path("/content/qugs_raw"))
    CACHE_DIR = _path("QUGS_CACHE_DIR", _keep / "cache")
    RUNS_DIR = _path("QUGS_RUNS_DIR", _keep / "runs")
    RESULTS_DIR = _path("QUGS_RESULTS_DIR", _keep / "results")
else:
    RAW_DIR = _path("QUGS_RAW_DIR", ROOT / "data" / "raw")
    CACHE_DIR = _path("QUGS_CACHE_DIR", ROOT / "data" / "cache")
    RUNS_DIR = _path("QUGS_RUNS_DIR", ROOT / "runs")
    RESULTS_DIR = _path("QUGS_RESULTS_DIR", ROOT / "results")
CONFIGS_DIR = ROOT / "configs"
# Reading the 1 GB cache from Drive joint by joint is slow, so Colab works on a copy on its own disk.
COLAB_CACHE_DIR = Path("/content/qugs_cache")

N_JOINTS = 30
N_SCENARIOS = 31  # scenario 0 is undamaged; scenario j has bolts loosened at joint j
SAMPLING_RATE = 1024
N_HEADER_LINES = 11
# Only the synthetic smoke test overrides this.
N_SAMPLES = int(os.environ.get("QUGS_N_SAMPLES") or 262144)
SMOKE_TEST = bool(os.environ.get("QUGS_N_SAMPLES"))
SEEDS = (0, 1, 2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_table(name: str) -> Path | None:
    """A results table from an earlier notebook: this machine's copy, or the one in the repository."""
    for folder in (RESULTS_DIR, ROOT / "results"):
        if (folder / "tables" / name).is_file():
            return folder / "tables" / name
    return None


def require_table(name: str) -> Path:
    path = find_table(name)
    if path is None:
        raise FileNotFoundError(f"{name} is missing: run notebook {name[:2]} to the end first")
    return path


def _shown(path: Path) -> str:
    """A path as printed in a notebook: never with the user's home folder, since outputs are committed."""
    for base, prefix in ((ROOT, ""), (Path.home(), "~/")):
        if path.is_relative_to(base):
            return prefix + path.relative_to(base).as_posix()
    return path.as_posix()


def environment_report() -> dict:
    """Versions, hardware and paths. The report must name the hardware actually used."""
    import psutil

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    RAW_DIR.parent.mkdir(parents=True, exist_ok=True)
    memory = psutil.virtual_memory()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "system": f"{platform.system()} {platform.release()}",
        "processor": platform.processor() or platform.machine(),
        "cpu threads": os.cpu_count(),
        "RAM (GB)": f"{memory.total / 1e9:.1f} total, {memory.available / 1e9:.1f} free",
        "GPU": gpu,
        "free disk (GB)": round(shutil.disk_usage(RAW_DIR.parent).free / 1e9, 1),
        "colab": IN_COLAB,
        "drive mounted": DRIVE_MOUNTED,
        "raw data": _shown(RAW_DIR),
        "cache": _shown(CACHE_DIR),
        "runs": _shown(RUNS_DIR),
    }


def print_environment() -> None:
    for key, value in environment_report().items():
        print(f"{key:>16}: {value}")
    if IN_COLAB and not DRIVE_MOUNTED:
        print("WARNING: Google Drive is not mounted, so the cache and runs will be lost on disconnect.")
