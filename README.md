# Decentralized 1D CNNs for bolt-loosening detection on QUGS

DI 504 (Foundations of Deep Learning) course project: a from-scratch PyTorch replication of Abdeljaber et al. (2017), one small 1D CNN per joint, on the Qatar University Grandstand Simulator benchmark, followed by a hyperparameter search with Optuna.
The specification is [docs/proposal.md](docs/proposal.md) and the agreed plan is [docs/plan.md](docs/plan.md).

## Stages

Each stage is one notebook. Run it, read the outputs, and decide whether to go on.

| Stage | Notebook | What it does | State |
|---|---|---|---|
| 0 | (none) | environment, `qugs/` package, tests | done |
| 1 | `notebooks/01_data.ipynb` | download, check, cache, first look | done |
| 2 | `notebooks/02_p1_replication.ipynb` | the paper's protocol, 1 → 3 → 30 joints | written, not run on the real data yet |
| 3 | `03_p2_replication`, `04_centralized` | train on the first 80 % of A; one 30-channel CNN | not written |
| 4 | `05_optuna` | hyperparameter search | not written |
| 5 | `06_final` | 3 seeds, then the single test on Dataset B | not written |

Notebook 02 stops twice and waits for you: read the curves, set `GO_TO_3_JOINTS` or `GO_TO_30_JOINTS` to `True`, and run on.
Finished joints are kept in `runs/`, so running a notebook again reloads them.

## Setup

Python 3.14. On a machine without an NVIDIA GPU:

```powershell
uv venv --seed --python 3.14 .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements-cpu.txt
```

With an NVIDIA GPU, install `requirements.txt` instead. In VS Code, pick `.venv` as the notebook kernel.

**Colab.** Install the Jupyter and Google Colab extensions in VS Code, sign in, choose a Colab GPU kernel and run *Mount Google Drive to Server*.
The first cell of each notebook then clones this repository (so push first) and keeps Colab's own PyTorch.
The cache, runs and results go to `MyDrive/qugs/`; the raw text files stay on Colab's disk.

## Data

Notebook 01 downloads two public Google Drive folders, 31 text files each (5.6 GB in all), into `data/raw/A/` and `data/raw/B/`:
[Dataset A](https://drive.google.com/drive/folders/1ZueMkiQGYM19JrThK3Aml7EZAk-AHleO),
[Dataset B](https://drive.google.com/drive/folders/1oOPjPrKLMPZfC4Forr5tjQJx292jSH19).
It caches each set as one `float32` array (recording × sensor × sample, about 1 GB). Nothing in `data/` or `runs/` is committed.

**Dataset B is for the final test only.** Notebook 01 runs pass/fail checks on it and nothing else.
`qugs.data.load_dataset_b` returns its signals only when every final model file exists, and refuses a second time unless a written reason is logged.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

To run a notebook from start to end on tiny synthetic data, without touching the real notebook or data:

```powershell
.venv\Scripts\python tests\smoke_notebook.py notebooks\01_data.ipynb
```

## Layout

```
qugs/            config, data, frames, models, train, diagnostics, evaluate, plots
configs/         paper.json (central.json and tuned.json come with notebooks 04 and 05)
notebooks/       one per stage, committed with their outputs
tests/           fast checks on synthetic data
results/         figures and tables for the report (written by the notebooks)
data/, runs/     downloaded data, cache, checkpoints (ignored by git)
```

## Settings of the replication

| Setting | Value | Source |
|---|---|---|
| Frame | 128 samples, scaled to [−1, 1] per frame | paper §6.1; `normalize.m` |
| Network | conv 64 and 32 filters, kernel 41, subsampling 2; dense 10, 10; 2 outputs (87,150 parameters) | paper §6.1 |
| Pooling | average | paper, Appendix A (see the conflict below) |
| Activation | tanh | authors' code (`fn 0`) |
| Starting weights | uniform in ±0.3 | form from the paper, Appendix A; the range is our choice (see below) |
| Loss | squared error summed over outputs and frames; targets 0 and 1 | paper Eq. 10; `generateCDF.m` |
| Updates | every 24 frames, plain gradient descent | authors' code (`update 24`) |
| Learning rate | 0.001; ×1.05 if the training error fell, otherwise ×0.7 | paper §6.1 |
| Stopping | 1 % training classification error, or 100 epochs | paper §6.1 |

"Authors' code" is [CNN_Simple.zip](http://onur-avci.com/CNN_Simple.zip) (`CNNTestApp_conf.cnn`, `createConf.m`, `generateCDF.m`, `normalize.m`); only its text files were read.

**One conflict to state in the report:** that package sets `ptype 0` (max pooling), while the paper's Appendix A describes averaging.
The package is a general demo with other sizes (512-sample frames, kernel 73), so the replication follows the paper.
The same caveat applies to the values taken from it: the paper does not report them.

**Starting weights.** The paper draws them from U(−*a*, *a*) but does not give *a*. We chose 0.3 on joint 1 under P1, from its training frames only:
0.3, 0.4, 0.5 and 0.7 all reach the 1 % target (3 seeds each), while ±0.05, ±0.1 and Xavier stay near chance because the learning-rate rule cuts the rate too early (1 seed each).
Of the four that work, only ±0.3 starts with fewer than half of the second convolution's outputs saturated (about 30 %, against 52 % or more).
All trials are in [results/tables/02_open_settings_joint01.csv](results/tables/02_open_settings_joint01.csv).

## Results

Nothing yet.
