"""Download, parse, check and cache the QUGS recordings, and guard Dataset B.

Each dataset is cached as one float32 array of shape (scenario, sensor, sample),
memory-mapped on load because it is about 1 GB.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

DRIVE_FOLDER_IDS = {
    "A": "1ZueMkiQGYM19JrThK3Aml7EZAk-AHleO",
    "B": "1oOPjPrKLMPZfC4Forr5tjQJx292jSH19",
}


def file_name(dataset: str, scenario: int) -> str:
    """zzzAU.TXT for the undamaged frame, zzzAD7.TXT for bolts loosened at joint 7."""
    return f"zzz{dataset}U.TXT" if scenario == 0 else f"zzz{dataset}D{scenario}.TXT"


def raw_path(dataset: str, scenario: int, raw_dir: Path | None = None) -> Path:
    return Path(raw_dir or config.RAW_DIR) / dataset / file_name(dataset, scenario)


def missing_files(dataset: str, raw_dir: Path | None = None) -> list[str]:
    paths = [raw_path(dataset, s, raw_dir) for s in range(config.N_SCENARIOS)]
    return [p.name for p in paths if not p.is_file() or p.stat().st_size == 0]


def download_dataset(dataset: str, raw_dir: Path | None = None) -> None:
    """Fetch the missing files of one public Drive folder. Files already present are kept."""
    missing = set(missing_files(dataset, raw_dir))
    if not missing:
        print(f"Dataset {dataset}: all {config.N_SCENARIOS} files are already here.")
        return
    import gdown

    folder = Path(raw_dir or config.RAW_DIR) / dataset
    folder.mkdir(parents=True, exist_ok=True)
    listing = gdown.download_folder(id=DRIVE_FOLDER_IDS[dataset], skip_download=True, quiet=True)
    by_name = {Path(item.path).name.lower(): item.id for item in listing or []}
    absent = sorted(name for name in missing if name.lower() not in by_name)
    if absent:
        raise FileNotFoundError(f"The Drive folder of Dataset {dataset} does not list {absent}")
    for i, name in enumerate(sorted(missing), 1):
        print(f"Dataset {dataset}: downloading {name} ({i}/{len(missing)})")
        # A dropped connection is retried and resumes the part already received.
        try:
            gdown.download(id=by_name[name.lower()], output=str(folder / name), quiet=False, resume=True, retries=5)
        except gdown.exceptions.FileURLRetrievalError:
            # Google's limit is often per file, so carry on with the others.
            print(f"  Google Drive refused {name} for now.")
    still = missing_files(dataset, raw_dir)
    if still:
        raise FileNotFoundError(
            f"Still missing after the download: {still}. Google Drive may be limiting downloads; "
            f"download them in a browser into {folder} and run this again."
        )


def read_header(path: Path, n_lines: int = config.N_HEADER_LINES) -> list[str]:
    with open(path, encoding="latin-1") as handle:
        return [handle.readline().rstrip("\r\n") for _ in range(n_lines)]


def parse_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """One ME'scope export -> time (samples,) and accelerations (30, samples) in m/s^2."""
    table = pd.read_csv(
        path, sep=r"\s+", skiprows=config.N_HEADER_LINES, header=None, dtype=np.float64, encoding="latin-1"
    ).to_numpy()
    if table.shape[1] != config.N_JOINTS + 1:
        raise ValueError(f"{path.name}: expected {config.N_JOINTS + 1} columns, found {table.shape[1]}")
    return table[:, 0], table[:, 1:].T.astype(np.float32)


def check_recording(time: np.ndarray, signals: np.ndarray, n_samples: int) -> dict[str, bool]:
    """Pass/fail integrity checks. They reveal nothing about the signal content."""
    rate = (len(time) - 1) / (time[-1] - time[0])
    return {
        "row count": signals.shape[1] == n_samples,
        "30 channels": signals.shape[0] == config.N_JOINTS,
        "1024 Hz": bool(np.all(np.diff(time) > 0) and abs(rate / config.SAMPLING_RATE - 1) < 1e-3),
        "no missing values": bool(np.isfinite(signals).all()),
        "no flat channel": bool((signals.max(axis=1) > signals.min(axis=1)).all()),
    }


def _cache_paths(dataset: str, cache_dir: Path | None) -> tuple[Path, Path]:
    folder = Path(cache_dir or config.CACHE_DIR)
    return folder / f"{dataset}.npy", folder / f"{dataset}.report.json"


def cache_report(dataset: str, cache_dir: Path | None = None) -> dict | None:
    """The integrity report of a finished cache, or None if there is no usable cache."""
    array_path, report_path = _cache_paths(dataset, cache_dir)
    if not (array_path.is_file() and report_path.is_file()):
        return None
    report = json.loads(report_path.read_text())
    return report if report["n_samples"] == config.N_SAMPLES else None


def build_cache(dataset: str, raw_dir: Path | None = None, cache_dir: Path | None = None) -> dict:
    """Parse the 31 text files one at a time into <cache>/<dataset>.npy and check each one.

    Channel statistics are recorded for Dataset A only. Dataset B gets integrity checks
    and nothing else, so that nothing about it can influence a choice.
    """
    missing = missing_files(dataset, raw_dir)
    if missing:
        raise FileNotFoundError(f"Dataset {dataset} is missing {len(missing)} files, e.g. {missing[0]}")
    array_path, report_path = _cache_paths(dataset, cache_dir)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    partial = array_path.with_suffix(".partial.npy")
    report_path.unlink(missing_ok=True)

    shape = (config.N_SCENARIOS, config.N_JOINTS, config.N_SAMPLES)
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=shape)
    checks: dict[str, dict[str, bool]] = {}
    stats: dict[str, list] = {"mean": [], "std": [], "min": [], "max": []}
    for scenario in range(config.N_SCENARIOS):
        path = raw_path(dataset, scenario, raw_dir)
        time, signals = parse_file(path)
        checks[path.name] = check_recording(time, signals, config.N_SAMPLES)
        failed = [name for name, ok in checks[path.name].items() if not ok]
        print(f"  {path.name:<12} {'ok' if not failed else 'FAILED: ' + ', '.join(failed)}")
        if failed:
            del out
            partial.unlink()
            raise ValueError(f"{path.name} failed: {', '.join(failed)}")
        out[scenario] = signals
        if dataset == "A":
            stats["mean"].append(signals.mean(axis=1, dtype=np.float64).tolist())
            stats["std"].append(signals.std(axis=1, dtype=np.float64).tolist())
            stats["min"].append(signals.min(axis=1).tolist())
            stats["max"].append(signals.max(axis=1).tolist())
    out.flush()
    del out
    partial.replace(array_path)

    report = {"dataset": dataset, "n_samples": config.N_SAMPLES, "checks": checks}
    if dataset == "A":
        report["stats"] = stats
    report_path.write_text(json.dumps(report))  # written last: it marks the cache as complete
    return report


def ensure_cache(dataset: str, raw_dir: Path | None = None, cache_dir: Path | None = None) -> dict:
    """Use the cache if it is complete; otherwise download what is missing and build it."""
    report = cache_report(dataset, cache_dir)
    if report:
        print(f"Dataset {dataset}: using the cache.")
        return report
    download_dataset(dataset, raw_dir)
    print(f"Dataset {dataset}: parsing")
    return build_cache(dataset, raw_dir, cache_dir)


class DatasetBGuardError(RuntimeError):
    """Raised when something tries to open Dataset B too early or a second time."""


def load_signals(dataset: str = "A", cache_dir: Path | None = None) -> np.ndarray:
    """Dataset A as a read-only (31, 30, samples) memory map."""
    if dataset != "A":
        raise DatasetBGuardError("Dataset B is only available through load_dataset_b, once the models are final.")
    path = _cache_paths("A", cache_dir)[0]
    if config.DRIVE_MOUNTED and path.is_relative_to(config.DRIVE):
        path = _copy_to_local_disk(path)
    return np.load(path, mmap_mode="r")


def _copy_to_local_disk(path: Path) -> Path:
    """Colab only: the cache stays on Drive, and the notebook reads a copy on Colab's own disk."""
    local = config.COLAB_CACHE_DIR / path.name
    if not local.is_file() or local.stat().st_size != path.stat().st_size:
        local.parent.mkdir(parents=True, exist_ok=True)
        print(f"Copying {path.name} from Drive to Colab's disk")
        shutil.copyfile(path, local)
    return local


def access_log(log_path: Path | None = None) -> list[dict]:
    path = Path(log_path or config.RUNS_DIR / "dataset_b_access.jsonl")
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_dataset_b(
    required_models: list, reason: str | None = None, cache_dir: Path | None = None, log_path: Path | None = None
) -> np.ndarray:
    """Dataset B's signals, for the single final test.

    All the final model files must exist. The first call is logged; any later call
    is refused unless a written reason is given, and the reason is logged too.
    """
    required = [Path(p) for p in required_models]
    if not required:
        raise DatasetBGuardError("List the final model files: Dataset B opens only when all of them exist.")
    missing = [p for p in required if not p.is_file()]
    if missing:
        raise DatasetBGuardError(f"{len(missing)} of {len(required)} final models are missing, e.g. {missing[0]}")
    path = Path(log_path or config.RUNS_DIR / "dataset_b_access.jsonl")
    previous = access_log(path)
    if previous and not (reason or "").strip():
        raise DatasetBGuardError(
            f"Dataset B was already opened on {previous[0]['time']}. To open it again, pass reason='...'."
        )
    signals = np.load(_cache_paths("B", cache_dir)[0], mmap_mode="r")
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "reason": (reason or "").strip() or "first and only test run",
        "models": len(required),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return signals
