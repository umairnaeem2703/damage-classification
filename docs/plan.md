# Implementation plan: decentralized 1D CNNs on QUGS

> **Status:** approved 26 December 2026. Stages 0 to 2 are done and notebooks 03 and 04 are written; `README.md` tracks the state of each stage.

## Context

`docs/proposal.md` defines the project, but the repo has no code yet. The final report and code are due **17 January 2027**, and the presentation is done. This plan turns the proposal into six notebooks plus a small helper package. Everything is tested on the laptop's CPU first, then moved to a Colab GPU. Umair runs every real training cell and supervises it step by step, following the training and validation checklist in the Week 6 lecture (`docs/course/DI504-Week06-Training.pdf`, slides 30–39).

**Terminology:** call this process **training diagnostics** everywhere: code, file names, notebooks, README and report.

## What we agreed

| Topic | Decision |
|---|---|
| Compute | Laptop CPU for testing, then a Colab GPU through Google's **VS Code Colab extension** (the Colab CLI doesn't support Windows) |
| Who runs | Claude writes the code and tests it on small synthetic data. **Umair runs all real training** and decides when to move on |
| Notebooks | One per stage, sharing helper `.py` files, submitted as a project zip |
| Raw data | Notebook 01 downloads both public Drive folders (62 files, about 5.6 GB) |
| Class mix | Train 1:1. Report the real 1:30 mix as the main result, with balanced 1:1 beside it |
| Optuna | Search on 8 joints, about 50 trials, then confirm the top 3 configurations on all 30 joints |
| Authors' zip | Umair approved downloading [CNN_Simple.zip](http://onur-avci.com/CNN_Simple.zip) (11.6 MB). Unpack it outside the repo, read only its text files, never run the `.exe` |
| Scope | Code, results, and report-ready figures and tables. The report text comes later |

## Findings that change the proposal or CLAUDE.md

- **The laptop has no NVIDIA GPU, no `.venv` and no `data/`**, although CLAUDE.md describes all three. It has an Intel Core 5 120U and 16 GB RAM, often with under 4 GB free. The report must name the hardware actually used, not the GTX 1650 Ti.
- **Python:** 3.11 and 3.15 are installed, but the pinned NumPy needs 3.12 or newer. Create a 3.14 environment with `uv` (installed), using the CPU build of the same PyTorch version (2.14.1).
- **Pooling is reported after all.** Appendix A of the paper describes subsampling by *averaging*, so the replication uses average pooling.
- **Activation and update mode are not in the paper**, but the authors' [configuration file](http://onur-avci.com/cnns/conf/) has explicit settings:
  - `fn`: 0 tanh, 1 sigmoid, 4 ReLU
  - `update`: 0 batch, 1 online, N > 1 every N samples
  - `ptype`: 0 max, 1 average

  Read the shipped values from `CNNTestApp_conf.cnn`, `createConf.m` and `normalize.m`, and cite them. If they are missing, notebook 02 compares tanh with ReLU and a few batch sizes on one joint.
- **The Optuna joint subset departs from the proposal**, so the report must say so.

## Directory

```
damage-classification/
├── README.md                  NEW  how to run each stage, data links, results summary
├── CLAUDE.md                  UPDATE  hardware, layout, decisions above
├── requirements-base.txt      NEW  shared pins, moved out of requirements.txt
├── requirements.txt           UPDATE  base + CUDA PyTorch
├── requirements-cpu.txt       NEW  base + CPU PyTorch + pytest (laptop)
├── qugs/                      NEW  helper package
│   ├── config.py              paths, Colab detection, seeds, run settings
│   ├── data.py                download, parse, cache, integrity checks, Dataset B guard
│   ├── frames.py              framing, P1/P2 splits, balancing, [-1, 1] scaling
│   ├── models.py              JointCNN (paper and tuned), CentralCNN
│   ├── train.py               training loop, paper's learning-rate rule, early stopping, resume
│   ├── diagnostics.py         training checks, live curves, curve diagnosis
│   ├── evaluate.py            frame metrics, PoD map, localization, false alarms, timing
│   └── plots.py               report-ready figures
├── configs/                   NEW  paper.json, central.json, tuned.json (written by notebook 05)
├── notebooks/                 NEW  01 to 06, committed with outputs
├── tests/                     NEW  fast pytest checks on synthetic data
├── results/figures, tables/   NEW  committed, used by the report
├── data/raw/{A,B}, data/cache/     ignored by git
└── runs/                           ignored: checkpoints, histories, Optuna database
```

`docs/`, `reference/` and `presentation/` stay as they are, including the uncommitted `.pptx` change.

## Notebooks

**01_data.** Download, check all 62 files, and parse one at a time into `A.npy` and `B.npy` (scenario × joint × time, float32, about 1 GB each). Arrays are memory-mapped because free RAM is limited. Shows raw and scaled frames, channel statistics, and damaged vs undamaged spectra. **For B it runs integrity checks only**, with no plots or comparisons.

- Dataset A folder: <https://drive.google.com/drive/folders/1ZueMkiQGYM19JrThK3Aml7EZAk-AHleO>
- Dataset B folder: <https://drive.google.com/drive/folders/1oOPjPrKLMPZfC4Forr5tjQJx292jSH19>

**02_p1_replication.** One joint, then 3, then all 30, using the diagnostic gates below. Ends with mean training error (the paper reports 0.54 %), held-out metrics, and a PoD map built only from held-out frames.

**03_p2_replication.** Same model, trained on the first 80 % of each recording in A and monitored on the last 20 %. It keeps the paper's own stopping rule, so validation is only watched here.

**04_centralized.** One CNN with 30 input channels and 31 classes, on the same split.

**05_optuna.** The 8 joints are spread evenly from easiest to hardest by notebook 03's validation score, in a fixed order so pruning is fair. TPE sampler, median pruner, paper configuration as trial 0, and the proposal's search space. The objective is mean validation macro-F1 on the real mix. The top 3 are retrained on all 30 joints, and the winner is frozen in `configs/tuned.json`.

**06_final.**
- *Part A* trains the frozen models with 3 seeds: paper, tuned, centralized, and ablations for loss and frame length.
- *Part B* opens Dataset B once and produces every table and figure.

## Training diagnostics

Each check is its own cell that prints pass or fail. The next cell refuses to run until the check passes.

| Lecture step | Check in the notebook |
|---|---|
| Normalize the input | Frames lie in [-1, 1], classes are 1:1, no missing values |
| Initialize by activation | Xavier for tanh, He for ReLU, with a plot of each layer's activations |
| Check the first loss | Finite and near the chance value (0.693 for cross-entropy) |
| Overfit first | 64 frames reach about 100 % training accuracy |
| Watch the training loss | Loss, error and learning rate update live each epoch and are saved to CSV |
| Inactive units | Share of dead ReLU or saturated tanh units per layer |
| Validation stage | Train vs validation curves with a hint (underfitting, overfitting, good fit). **Umair makes the call** |
| Scale up | A timing cell estimates the full run before going from 1 to 3 to 30 joints |

## Technical choices

- **Paper model:** two convolutions (64 and 32 filters, kernel 41, pooling 2), two dense layers of 10, and 2 outputs. Without padding, lengths go 128 → 88 → 44 → 4 → 1. That gives 87,150 parameters (the proposal's 87 k), and a test checks this count.
- **Paper's learning-rate rule:** starts at 0.001, ×1.05 if the epoch's training MSE fell, otherwise ×0.7. Stops at 1 % training error or 100 epochs. The loss is *summed* over outputs and samples as in Eq. 10, because PyTorch's default averaging would silently shrink the learning rate.
- **P2 boundary:** sample 209,408 of 262,144 (79.9 %). It divides evenly by 128, 256 and 512, so every frame length uses the same split.
- **Balanced scores** come from class weights on the full evaluation set, not a random subsample, so they add no noise.
- **Dataset B guard:** one function returns B's signals. It requires all final models to exist and refuses a second run unless a written reason is logged.
- **Resume:** each joint saves its checkpoint, history and settings, and finished joints are skipped after a Colab disconnect. The Optuna database is copied to Drive after every trial.
- **Search models** use padded convolutions so every depth and kernel size is valid. The report will note this difference.

## Colab workflow

1. Umair installs the Jupyter and Google Colab extensions in VS Code and signs in.
2. Claude commits and pushes only with Umair's OK. The repo is public, so Colab clones it without credentials.
3. Each notebook's first cell detects Colab, clones the repo, and installs only what is missing. It keeps Colab's own PyTorch and prints all versions.
4. Mount Drive with the extension's *Mount Google Drive to Server* command. The cache and `runs/` live there (about 2 GB plus checkpoints).
5. Run 01 once on Colab to build the cache there, which avoids uploading 2 GB from the laptop.

## Order of work

Build one stage, test it, then stop for Umair to run it, because each stage's results shape the next.

| Stage | Claude delivers | Umair runs and decides | Target |
|---|---|---|---|
| 0 | Environment, `qugs/`, tests, README, CLAUDE.md update, settings from the authors' zip | Install the VS Code extensions | 27 Dec |
| 1 | Notebook 01 | Download and check the data | 28 Dec |
| 2 | Notebook 02 | 1 → 3 → 30 joints on CPU | 31 Dec |
| 3 | Notebooks 03 and 04, Colab setup | CPU check on 1 joint, then full run on Colab | 4 Jan |
| 4 | Notebook 05 | Time one trial, then run the search | 8 Jan |
| 5 | Notebook 06 | Final training, then the single test on B | 10 Jan |
| – | Figures and tables ready | Write the report | 17 Jan |

**The new session does stages 0 and 1, then stops.**

## Risks

- **Results may drop sharply from A to B**, since the paper never tested on a separate recording. That is a valid finding, not a bug to tune away.
- **One-sample-at-a-time updates may be slow**, and a GPU won't help much with them. If the timing cell shows this, all 30 joint models can be trained together in one batched pass.
- **Longer frames make frame-level F1 look better**, so frame lengths are also compared on PoD and localization.
- **Google Drive may limit downloads.** The fallback is a manual browser download into `data/raw/`, which the same integrity check covers.

## Verification

- **Unit tests** (`.venv/Scripts/python -m pytest tests`, synthetic data, designed to finish in under a minute):
  - parsing a small fake file with 11 header lines
  - frame counts, no overlap between train and validation, and scaling, including constant frames
  - the 87,150 parameter count and the learning-rate rule on a known loss sequence
  - PoD and localization on a hand-made example
  - the Dataset B guard refusing early and repeated access
- **Notebook smoke test:** Claude runs each notebook on a tiny synthetic dataset, writing to a scratch copy so the real notebooks keep only real outputs.
- **Real data checks:** 62 files, 262,144 rows, 30 channels, 1024 Hz, no missing values.
- **Replication check:** P1 mean training error compared with the paper's 0.54 %.
- **Colab check:** one joint with the same seed on CPU and Colab gives similar curves before the full run.

## Sources

- [Colab CLI README](https://github.com/googlecolab/google-colab-cli) (Linux and macOS only)
- [Colab VS Code extension](https://github.com/googlecolab/colab-vscode) (Drive mount command)
- [Authors' configuration file](http://onur-avci.com/cnns/conf/) and [MATLAB code](http://onur-avci.com/cnns/matlab/) pages
- [QUGS download page](https://www.structuralvibration.com/benchmark/download/)
