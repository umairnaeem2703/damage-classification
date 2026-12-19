# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

DI 504 (Foundations of Deep Learning) course project: a from-scratch **PyTorch** replication of the decentralized 1D CNN for bolt-loosening detection and localization on the **QUGS** (Qatar University Grandstand Simulator) benchmark. The paper being replicated is Abdeljaber et al. 2017 (in `docs/papers/`). Avci et al. 2021 is a review that only summarizes the method. The "improvement" is hyperparameter search with **Optuna**.

`docs/proposal.md` is the spec. Read its "Solution strategy" section before designing anything. It defines the preprocessing, the two evaluation protocols, the baselines, the Optuna search space and the metrics. `docs/course/project_guideline.pdf` holds the course requirements.

The project is at an early stage: there is no project code yet, only the proposal, the environment and the raw data.

## Repository layout

- `docs/`: project proposal (`proposal.md`), presentation notes, Q&A, `transcript.md`, `resources.md` (data links)
- `docs/papers/`: the two reference papers (Abdeljaber 2017, Avci 2021)
- `docs/course/`: course guideline and lecture slides
- `presentation/`: the project presentation (.pptx)
- `reference/`: third-party reference notebook (not to be extended)
- Root: `CLAUDE.md`, `requirements.txt`, `.gitignore`, `.vscode/`. The project notebook(s) and code will go in their own folder, not the root.

## Environment and commands

Windows, Python 3.14 venv in `.venv`, GTX 1650 Ti (4 GB VRAM), CUDA 12.6 PyTorch wheels.

The `python` on PATH may belong to another project's venv, which has CPU-only torch and no Optuna. Always call the venv's interpreter explicitly:

```bash
.venv/Scripts/python -m pip install -r requirements.txt   # PyTorch cu126 index is set inside requirements.txt
.venv/Scripts/python -c "import torch; print(torch.cuda.is_available())"
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb   # run a notebook headless, keeping its outputs
.venv/Scripts/optuna --help                                                          # Optuna CLI (studies stored in *.db, gitignored)
```

No test suite, linter or build is configured.

## Data

- **Not in git.** `data/` is gitignored. Download links are in `docs/resources.md` (benchmark site and a Google Drive mirror; `gdown` is installed for this).
- **Layout:** `data/raw/A/` and `data/raw/B/` hold two independent recording campaigns. In each, `zzz{A|B}U.TXT` is the undamaged frame and `zzz{A|B}D{n}.TXT` (n = 1–30) has bolts loosened at joint n. That gives 31 files per set, about 90 MB each.
- **File format:** ME'scope text export. There are **11 header lines**, then 262,144 tab-separated rows (256 s at 1024 Hz). Column 0 is time. Columns 1–30 are accelerations in m/s², in the header's DOF order 1–30, one uniaxial sensor per joint. Parsing the text is slow, so parse it once and cache float32 arrays as `.npy`/`.npz`, which are gitignored.
- Per-joint task (from the paper): joint *j*'s binary CNN sees only channel *j*. "Damaged" frames come from `D{j}`, and "undamaged" frames come from `U` plus every other `D{k}`. Signals are cut into 128-sample frames (2,048 per signal), undamaged frames are undersampled to the damaged count, and each frame is scaled to [−1, 1]. Probability of damage (PoD) is the share of a recording's frames that a joint's CNN labels damaged.

## Rules that span the whole project

- **Deliverable is a new Jupyter notebook with cell outputs.** It must show raw and processed data, the network definition, training loss curves and evaluation metrics, with markdown explaining each step. Helper `.py` modules are allowed. Weights and datasets must never be committed: `models/`, `runs/`, `*.pt` and `*.db` are gitignored.
- **PyTorch only for models.** Deep-learning baselines only (the paper's CNN config, a centralized 30-channel/31-class CNN). Classical ML models are out of scope. scikit-learn is used only for metrics.
- **No leakage into Dataset B.** Protocol P2 trains and tunes on A, using the last 20 % of each recording as validation, and tests on B exactly once. B is never touched during the Optuna search. Protocol P1, a random 50/50 frame split on A, exists only for comparability with the paper.
- The Optuna search uses one configuration shared by all 30 joints. Its objective is mean validation macro-F1, reported joint by joint so pruning works. Final results are mean ± SD over 3 seeds.
- `reference/GitHub_QUGS_1DCNN.ipynb` is a **third-party Keras reference notebook** (Colab paths, a centralized model, and a checkpoint chosen on the test set). Use it for reference only. Don't extend it, and cite it if any code block is reused.

## Deadlines

Proposal 2026-11-22 · presentation 2026-12-17 / 24 / 31 (8 min max) · final report (IEEE format, 7 pages max) and code 2027-01-17.
