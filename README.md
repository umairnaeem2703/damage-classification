# Decentralized 1D CNNs for bolt-loosening detection on QUGS

DI 504 (Foundations of Deep Learning) course project: a from-scratch PyTorch replication of Abdeljaber et al. (2017), one small 1D CNN per joint, on the Qatar University Grandstand Simulator benchmark, followed by a hyperparameter search with Optuna.
The specification is [docs/proposal.md](docs/proposal.md) and the agreed plan is [docs/plan.md](docs/plan.md).

## Stages

Each stage is one notebook. Run it, read the outputs, and decide whether to go on.

| Stage | Notebook | What it does | State |
|---|---|---|---|
| 0 | (none) | environment, `qugs/` package, tests | done |
| 1 | `notebooks/01_data.ipynb` | download, check, cache, first look | done |
| 2 | `notebooks/02_p1_replication.ipynb` | the paper's protocol, 1 → 3 → 30 joints; max pooling as a sensitivity check | done |
| 3 | `notebooks/03_p2_replication.ipynb`, `notebooks/04_centralized.ipynb` | train on the first 80 % of A; one 30-channel CNN | 03 done, 04 not run yet |
| 4 | `05_optuna` | hyperparameter search | not written |
| 5 | `06_final` | 3 seeds, then the single test on Dataset B | not written |

The notebooks stop at each decision and wait for you: read the curves, set the `GO_…` variable to `True`, and run on.
In notebook 02 they are already `True`, because the saved copy was run to the end.
Finished networks are kept in `runs/`, so running a notebook again reloads them.
Run the notebooks in order: 03 needs the tables of 02, and 04 needs those of 03.

## Setup

Python 3.14. On a machine without an NVIDIA GPU:

```powershell
uv venv --seed --python 3.14 .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements-cpu.txt
```

With an NVIDIA GPU, install `requirements.txt` instead. In VS Code, pick `.venv` as the notebook kernel.

### Colab

Install the Jupyter and Google Colab extensions in VS Code and sign in. Then, for each notebook:

1. **Commit and push.** Colab clones this repository from GitHub, so it only sees what is pushed.
2. Open the notebook in VS Code and choose a Colab **GPU** kernel. The first cell of notebook 03 mounts Google Drive. For the others, run *Mount Google Drive to Server* first.
3. Run the notebook. The setup cell clones or updates the code. In notebooks 03 and 04 it also prints the code version. Colab keeps its own PyTorch.
4. **Copy the results back.** The notebook and its outputs are saved on the laptop, but tables and figures go to `MyDrive/qugs/results/`.
   Copy them into `results/` here and commit them. Copy `MyDrive/qugs/runs/` into `runs/` too if you want to continue on the laptop.

**Dataset A on Colab.** The first notebook that needs it downloads the 31 text files and builds the cache in `MyDrive/qugs/cache/`.
To skip that, upload `A.npy` and `A.report.json` from the laptop's `data/cache/` (about 1 GB) into that Drive folder.
Later sessions copy the cache from Drive to Colab's own disk, because reading it from Drive is slow.

**Which machine?** Notebook 03 also runs on the laptop. Notebook 04 needs roughly a minute per epoch there, so use Colab for it.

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

Add a folder at the end to keep the output. Use the same folder for 02, 03 and 04, in that order, because each reads the tables of the one before.

## Layout

```
qugs/            config, data, frames, models, train, diagnostics, evaluate, plots
configs/         paper.json, central.json (tuned.json comes with notebook 05)
notebooks/       one per stage, committed with their outputs
tests/           fast checks on synthetic data
results/         figures and tables for the report (written by the notebooks)
log/             problems met, how they were solved, and the numbers behind it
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
Notebook 02 repeats the training with max pooling as a sensitivity check (see [Results](#results)).

**Starting weights.** The paper draws them from U(−*a*, *a*) but does not give *a*. We chose 0.3 on joint 1 under P1, from its training frames only and with average pooling:
0.3, 0.4, 0.5 and 0.7 all reach the 1 % target (3 seeds each), while ±0.05, ±0.1 and Xavier stay near chance because the learning-rate rule cuts the rate too early (1 seed each).
Of the four that work, only ±0.3 starts with fewer than half of the second convolution's outputs saturated (about 30 %, against 52 % or more).
All trials are in [results/tables/02_open_settings_joint01.csv](results/tables/02_open_settings_joint01.csv).

### The centralized network

This baseline is ours, not the paper's. [configs/central.json](configs/central.json) keeps the paper's frame, convolution layers, activation, pooling, loss, batch size and stopping rule. It changes:

| Setting | Value | Reason |
|---|---|---|
| Inputs and outputs | 30 sensors, 31 classes (0 = undamaged) | one network for the whole structure |
| Dense layers | 64, 64 | 10 neurons would be a narrow passage in front of 31 classes |
| Optimizer | Adam, 0.001 | with the paper's learning-rate rule it stayed at chance on synthetic data |
| Starting weights | uniform in ±0.1 | the first convolution adds up 30 sensors, so ±0.3 starts too large |

The network has 171,071 parameters, against 2,614,500 for the 30 joint networks together. These settings were chosen on synthetic data only
(see entry 3.1 of the [development log](log/development_log.md)), so check the training curves of notebook 04 before trusting the comparison.

## Results

**Protocol P1 (notebook 02).** The frames of each Dataset A recording are split at random, half for training and half held out.
Both halves come from the same recordings, so the held-out scores can be optimistic for a new recording. Errors and scores are means over the 30 joints, from one seed.

| | Average pooling (main) | Max pooling (check) | Paper |
|---|---|---|---|
| Training error | 0.84 % | 0.83 % | 0.54 % |
| Joints that reached 1 % training error | 29 of 30 | 30 of 30 | |
| Held-out error, balanced mix (1:1) | 9.8 % | 12.4 % | |
| Held-out error, real mix (1:30) | 10.5 % | 12.8 % | |
| Macro-F1, real mix | 0.67 | 0.63 | |
| Precision / recall, real mix | 0.26 / 0.91 | 0.21 / 0.88 | |
| Damaged joint has the highest PoD | 30 of 30 recordings | 30 of 30 recordings | |
| False alarms (undamaged joint with PoD above 0.5) | 23 of 900 | 19 of 900 | |

PoD, the probability of damage, is the share of a recording's frames that a joint's network labels damaged. The paper gives no frame-level results on unseen frames.

* **Localization works, detection is weaker.** With average pooling, the networks of joints 2, 29 and 30 also call the undamaged frame damaged (PoD 0.70, 0.76 and 0.59).
* **Held-out error differs a lot between joints:** from 2.4 % (joint 28) to 20.5 % (joint 30) with average pooling.
* **The pooling type does not explain the gap to the paper's 0.54 %.** Training error is almost the same, but max pooling has the higher held-out error on 26 of 30 joints. The range of the starting weights was chosen with average pooling, which may favour it.

![PoD map with average pooling: one row per recording, one column per joint's network](results/figures/02_pod_map.png)

Tables: [metrics per joint](results/tables/02_joint_metrics.csv), [average against max pooling](results/tables/02_pooling_comparison.csv). All figures are in [results/figures/](results/figures/).

**Protocol P2 (notebook 03).** The same networks train on the first 80 % of each Dataset A recording and are validated on the last 20 %.
P2 also has more training frames than P1, so a third run repeats P2 with P1's 1,024 frames per class. Means over the 30 joints, one seed. P1 was trained on the laptop CPU and P2 on a Colab Tesla T4; joint 1 under P2 gave the same result on both.

| | P1, 1,024 frames per class | P2, 1,024 frames per class | P2, 1,636 frames per class (main) |
|---|---|---|---|
| Training error | 0.84 % | 0.92 % | 0.87 % |
| Held-out error, balanced mix (1:1) | 9.8 % | 9.6 % | 7.6 % |
| Held-out error, real mix (1:30) | 10.5 % | 10.3 % | 7.8 % |
| Macro-F1, real mix | 0.67 | 0.67 | 0.71 |
| Precision / recall, real mix | 0.26 / 0.91 | 0.27 / 0.91 | 0.32 / 0.93 |
| Damaged joint has the highest PoD | 30 of 30 recordings | 30 of 30 recordings | 30 of 30 recordings |
| False alarms (undamaged joint with PoD above 0.5) | 23 of 900 | 21 of 900 | 12 of 900 |

* **The split makes no measurable difference.** With equal training size, the balanced error changes by −0.2 ± 0.2 points (mean and standard error over the joints).
* **More training data helps.** Going from 1,024 to 1,636 frames per class changes it by −2.0 ± 0.3 points, and 28 of 30 joints improve.
* **The undamaged frame stays a problem.** The networks of joints 2, 29 and 30 still call it damaged (PoD 0.61, 0.67 and 0.55).
* **None of this tests a new recording.** Training and validation frames still come from the same recordings; only Dataset B can show how much is lost there.

![PoD map under P2: one row per recording, one column per joint's network](results/figures/03_pod_map.png)

Tables: [metrics per joint](results/tables/03_joint_metrics.csv), [the three runs](results/tables/03_split_and_size_comparison.csv), [changes per step](results/tables/03_split_and_size_steps.csv).

The centralized network (notebook 04), the Optuna search and the test on Dataset B have not been run yet.
