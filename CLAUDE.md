# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

DI 504 (Foundations of Deep Learning) course project: a from-scratch **PyTorch** replication of the decentralized 1D CNN for bolt-loosening detection and localization on the **QUGS** (Qatar University Grandstand Simulator) benchmark. The paper being replicated is Abdeljaber et al. 2017 (in `docs/papers/`). Avci et al. 2021 is a review that only summarizes the method. The "improvement" is hyperparameter search with **Optuna**.

`docs/proposal.md` is the spec. Read its "Solution strategy" section before designing anything. It defines the preprocessing, the two evaluation protocols, the baselines, the Optuna search space and the metrics. `docs/course/project_guideline.pdf` holds the course requirements.

`docs/plan.md` is the agreed implementation plan: six notebooks, one per stage, plus the `qugs/` helper package. `README.md` shows which stages are done. Claude writes the code and tests it on small synthetic data; **the user runs every real training cell** and decides when to move on. Build one stage, test it, then stop.

Call the process of watching and checking training **training diagnostics** everywhere: code, file names, notebooks, README and report.

## Repository layout

- `qugs/`: helper package (`config`, `data`, `frames`, `models`, `train`, `diagnostics`, `evaluate`, `plots`)
- `configs/`: network and training settings as JSON (`paper.json`; `central.json` and `tuned.json` come with notebooks 04 and 05)
- `notebooks/`: one per stage, committed with outputs
- `tests/`: pytest checks on synthetic data, and `smoke_notebook.py`
- `results/`: figures and tables for the report, committed
- `log/development_log.md`: problems, resolutions and their metrics, by phase; add to it as each stage is built
- `docs/`: proposal, plan, presentation notes, Q&A, `resources.md` (data links); `docs/papers/`, `docs/course/`
- `presentation/`: the project presentation (.pptx)
- `reference/`: third-party reference notebook (not to be extended)

## Environment and commands

The development laptop is Windows with an Intel Core 5 120U, 16 GB RAM (often under 4 GB free) and **no NVIDIA GPU**. It is for testing; full training runs on a Colab GPU through the VS Code Google Colab extension. The report must name the hardware actually used.

Python 3.14 venv in `.venv`, built from `requirements-cpu.txt` (`requirements.txt` for an NVIDIA GPU; both include `requirements-base.txt`). The `python` on PATH is not this venv, so always call its interpreter explicitly:

```bash
.venv/Scripts/python -m pip install -r requirements-cpu.txt
.venv/Scripts/python -m pytest                                              # synthetic data, about a minute
.venv/Scripts/python tests/smoke_notebook.py notebooks/01_data.ipynb        # run a notebook on synthetic data
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb   # real run, keeping outputs
```

No linter or build is configured.

## Committed outputs carry no local paths

The repository is public and notebooks are committed with their outputs, so no output may contain a home-folder path or username. Print paths relative to the repository (see `config.environment_report`), not `sys.executable` or a resolved path, and check before every commit that this finds nothing (warnings and tracebacks can carry paths too):

```bash
git grep --cached -n -I -E "[A-Za-z]:..?Users|/home/[a-z]"
```

## Data

- **Not in git.** `data/` is gitignored. Notebook 01 downloads both public Drive folders (links in `README.md`), then caches each set as `data/cache/{A,B}.npy` (scenario × sensor × sample, float32) with a `.report.json` of integrity checks. Read Dataset A with `qugs.data.load_signals("A")`.
- **Layout:** `data/raw/A/` and `data/raw/B/` hold two independent recording campaigns. In each, `zzz{A|B}U.TXT` is the undamaged frame and `zzz{A|B}D{n}.TXT` (n = 1–30) has bolts loosened at joint n. That gives 31 files per set, about 90 MB each.
- **File format:** ME'scope text export. There are **11 header lines**, then 262,144 tab-separated rows (256 s at 1024 Hz). Column 0 is time. Columns 1–30 are accelerations in m/s², in the header's DOF order 1–30, one uniaxial sensor per joint. Parsing the text is slow, so parse it once and cache float32 arrays as `.npy`/`.npz`, which are gitignored.
- Per-joint task (from the paper): joint *j*'s binary CNN sees only channel *j*. "Damaged" frames come from `D{j}`, and "undamaged" frames come from `U` plus every other `D{k}`. Signals are cut into 128-sample frames (2,048 per signal), undamaged frames are undersampled to the damaged count, and each frame is scaled to [−1, 1]. Probability of damage (PoD) is the share of a recording's frames that a joint's CNN labels damaged.

## Rules that span the whole project

- **Deliverable is a project zip with the six notebooks (with cell outputs), the package and the results.** The notebooks must show raw and processed data, the network definition, training loss curves and evaluation metrics, with markdown explaining each step. Weights and datasets must never be committed: `data/`, `models/`, `runs/`, `*.pt` and `*.db` are gitignored.
- **PyTorch only for models.** Deep-learning baselines only (the paper's CNN config, a centralized 30-channel/31-class CNN). Classical ML models are out of scope. scikit-learn is used only for metrics.
- **No leakage into Dataset B.** Protocol P2 trains and tunes on A, using the last 20 % of each recording as validation, and tests on B exactly once. B is never touched during the Optuna search. Its signals come only from `qugs.data.load_dataset_b`, which requires all final model files and logs each access; before that, B gets pass/fail integrity checks only (no plots, statistics or comparisons). Protocol P1, a random 50/50 frame split on A, exists only for comparability with the paper.
- Class mix: train 1:1; report the real 1:30 mix as the main result with balanced 1:1 beside it.
- The Optuna search uses one configuration shared by all 30 joints. It searches 8 joints (about 50 trials), then confirms the top 3 configurations on all 30; the report must say this departs from the proposal. Its objective is mean validation macro-F1, reported joint by joint so pruning works. Final results are mean ± SD over 3 seeds.
- The replication uses average pooling (paper, Appendix A) although the authors' demo package sets max pooling; see the settings table in `README.md`.
- `reference/GitHub_QUGS_1DCNN.ipynb` is a **third-party Keras reference notebook** (Colab paths, a centralized model, and a checkpoint chosen on the test set). Use it for reference only. Don't extend it, and cite it if any code block is reused.

## Deadlines

Proposal 2026-11-22 · presentation 2026-12-17 / 24 / 31 (8 min max) · final report (IEEE format, 7 pages max) and code 2027-01-17.
