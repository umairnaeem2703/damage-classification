"""Run a notebook on tiny synthetic data, so the real notebook keeps only real outputs.

    .venv/Scripts/python tests/smoke_notebook.py notebooks/01_data.ipynb [scratch folder]

Everything (data, cache, runs, results and the executed copy) goes to the scratch folder,
a temporary one by default. Training is cut to 5 epochs, so the scores mean nothing.
Notebooks 03 and 04 compare themselves with the notebook before them. They take its tables from the scratch
folder, so run 02, 03 and 04 one after the other with the same one. Otherwise the committed tables are used.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from synthetic import make_signals, write_dataset  # noqa: E402

N_SAMPLES = 8192


def main(notebook: Path, scratch: Path) -> None:
    signals = make_signals(N_SAMPLES)
    for dataset in "AB" if notebook.stem.startswith("01") else "A":  # B is not read before notebook 06
        if not (scratch / "cache" / f"{dataset}.report.json").is_file():
            write_dataset(scratch / "raw", dataset, signals)
    env = dict(
        os.environ,
        QUGS_N_SAMPLES=str(N_SAMPLES),
        QUGS_RAW_DIR=str(scratch / "raw"),
        QUGS_CACHE_DIR=str(scratch / "cache"),
        QUGS_RUNS_DIR=str(scratch / "runs"),
        QUGS_RESULTS_DIR=str(scratch / "results"),
    )
    subprocess.run(
        [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", str(notebook.resolve()),
         "--output-dir", str(scratch), "--output", f"executed_{notebook.stem}"],
        env=env, check=True,
    )
    print(f"{notebook.name} ran on synthetic data; executed copy in {scratch}")


if __name__ == "__main__":
    target = Path(sys.argv[1])
    if len(sys.argv) > 2:
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        main(target, Path(sys.argv[2]).resolve())
    else:
        with tempfile.TemporaryDirectory() as folder:
            main(target, Path(folder))
