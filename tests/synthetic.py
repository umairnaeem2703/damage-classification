"""Small synthetic stand-ins for the QUGS recordings. They say nothing about real performance."""

from pathlib import Path

import numpy as np
import pandas as pd

from qugs import data

HEADER = [f"header line {i} (m/s\u00b2)" for i in range(1, 12)]


def make_signals(n_samples: int = 2048, seed: int = 0) -> np.ndarray:
    """(31, 30, samples) white noise; sensor j in recording Dj also carries a 90 Hz tone."""
    rng = np.random.default_rng(seed)
    signals = rng.standard_normal((31, 30, n_samples)).astype(np.float32)
    tone = 4 * np.sin(2 * np.pi * 90 * np.arange(n_samples) / 1024)
    for joint in range(1, 31):
        signals[joint, joint - 1] += tone.astype(np.float32)
    return signals


def write_recording(path: Path, signals: np.ndarray) -> None:
    """One recording in the ME'scope text layout: 11 header lines, then tab-separated rows."""
    time = np.arange(signals.shape[1]) / 1024
    table = pd.DataFrame(np.column_stack([time, signals.T]))
    rows = table.to_csv(sep="\t", header=False, index=False, float_format="%.6E", na_rep="NaN", lineterminator="\n")
    with open(path, "w", encoding="latin-1", newline="") as handle:
        handle.write("".join(line + "\r\n" for line in HEADER))
        handle.write(rows.replace("\n", "\t\r\n"))  # ME'scope-like trailing tab


def write_dataset(raw_dir: Path, dataset: str, signals: np.ndarray) -> None:
    folder = Path(raw_dir) / dataset
    folder.mkdir(parents=True, exist_ok=True)
    for scenario in range(len(signals)):
        write_recording(folder / data.file_name(dataset, scenario), signals[scenario])
