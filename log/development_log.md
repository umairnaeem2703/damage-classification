# Development log

Problems met while building this project, what was done about each, and the numbers behind the decision.
Phases are the stages of [docs/plan.md](../docs/plan.md). Newest phase last; add new entries under their phase.

**Status:** *Solved*, *Accepted* (kept on purpose, to be stated in the report) or *Open*.
**Sources:** files are linked. "Session notes" means the number was seen while working and no file in the repository holds it.

## Overview

| ID | Problem | Resolution | Status |
|---|---|---|---|
| 0.1 | No GPU, environment or data on the laptop | CPU build for testing, Colab planned for the large runs | Solved |
| 0.2 | Pinned packages fit neither Python 3.11 nor 3.15 | Python 3.14 | Solved |
| 0.3 | `uv` could not install Python in its default folder | Another install folder | Solved |
| 0.4 | The paper leaves out several settings | Taken from the authors' demo code | Accepted |
| 0.5 | Paper and authors' code disagree on pooling | Average pooling; max pooling checked in 2.7 | Accepted |
| 0.6 | First-loss check failed on synthetic data | Zero-mean test data | Solved |
| 0.7 | Integrity report could not be saved | Store a plain true/false value | Solved |
| 1.1 | Google Drive refused 24 files of Dataset B | Browser download; notebook tolerates missing B files | Solved |
| 1.2 | Notebook outputs showed local paths | Relative paths and a check before each commit | Solved |
| 2.1 | Synthetic notebook test took 8 minutes | At most 5 epochs in that test | Solved |
| 2.2 | Joint 1 did not learn (43.4 % training error) | Starting weights from ±0.3 instead of Xavier | Solved |
| 2.3 | Overfit check failed at 500 epochs | Limit raised to 1,500 | Solved |
| 2.4 | Batches of one frame were skipped | Bug fixed, test added | Solved |
| 2.5 | ±0.5 weights saturated the second convolution | ±0.3 | Solved |
| 2.6 | Training 30 joints one by one is slow | Three processes at a time | Solved |
| 2.7 | Training error 0.84 %, paper 0.54 % | Max pooling tested; it does not explain the gap | Accepted |
| 2.8 | Large gap between training and held-out error | Not caused by the split; more training data lowers it (3.3) | Open |
| 2.9 | False alarms on the undamaged frame | None yet | Open |
| 2.10 | Joint 25 missed the 1 % target | Reported as it is | Accepted |
| 3.1 | The centralized network does not learn with the paper's learning-rate rule | Adam and starting weights within ±0.1 | Open until the real run |
| 3.2 | 1 % training error can hide a weak class | Notebook 04 prints the weakest classes | Solved |
| 3.3 | P1 and P2 differ in more than the split | Extra P2 run with P1's training size | Solved |
| 3.4 | The centralized network is slow on the laptop | Colab GPU | Open until the real run |
| 3.5 | Reading the 1 GB cache from Google Drive is slow | Copied to Colab's disk first | Solved |
| 3.6 | First limit for comparing two machines was too loose | 0.5 % over 10 epochs | Solved |

## Phase 0: environment, package and tests

**0.1 No GPU, environment or data (Solved).**
The laptop has an Intel Core 5 120U, 16 GB RAM and no NVIDIA GPU, although the early project notes assumed one.
Requirements were split into a shared base with CPU and CUDA variants. Arrays are memory-mapped because free RAM is often under 4 GB.
The report must name the hardware actually used.

**0.2 Python version (Solved).**
Python 3.11 is too old for the pinned NumPy, and `h5py==3.16.0` has no ready-made Windows package for 3.15.
Python 3.14 was installed next to them, which kept every pinned version. *Source: session notes.*

**0.3 Python install folder (Solved).**
`uv` failed in its default folder, and files placed there from the desktop app were invisible to VS Code.
Python now lives in `.uv-python` in the home folder. Do not delete that folder: `.venv` depends on it.

**0.4 Settings missing from the paper (Accepted).**
The paper does not give the activation or the update frequency. The authors' `CNN_Simple.zip` gives tanh, an update every 24 frames and targets of 0 and 1.
That code is a general demo with other sizes (512-sample frames, kernel 73), so the report must say where these values come from.
*Source: [configs/paper.json](../configs/paper.json).*

**0.5 Pooling conflict (Accepted).**
The proposal assumed the paper does not report pooling, but its Appendix A describes averaging. The authors' code sets max pooling.
The replication follows the paper. Entry 2.7 measures the difference.

**0.6 First-loss check on synthetic data (Solved).**
The check failed because the synthetic test signals were not centred on zero. The network was fine:
on zero-mean signals its first loss was 0.998 to 1.020 (expected 1.0), and it memorised 64 frames in 33 epochs. *Source: session notes.*

**0.7 Integrity report (Solved).**
The 1024 Hz check returned a NumPy value that JSON cannot store. Notebook 01 would have stopped after parsing all of Dataset A.
Synthetic testing caught it before the real run.

## Phase 1: data

**1.1 Google Drive refused downloads (Solved).**
After all 31 files of Dataset A and 7 of 31 of Dataset B, Drive refused the other 24, most likely because of its download limit.

- The download now retries, resumes partial files, and skips a refused file instead of stopping.
- Notebook 01 can finish with Dataset A alone, since B is only needed in the final test.
- The 24 files were downloaded in a browser.

**Result:** 31 of 31 files pass every check in both sets (262,144 rows, 30 channels, 1024 Hz, no missing values, no flat channel).
*Source: [notebook 01](../notebooks/01_data.ipynb).*

**1.2 Local paths in a public repository (Solved).**
Two cells of notebook 01 printed full paths with the Windows username. The code now prints relative paths, and the commit was amended before it was pushed.
`CLAUDE.md` has a search command to run before every commit.

## Phase 2: replication under protocol P1

**2.1 Slow synthetic test (Solved).**
The notebook test took 8 minutes. It now trains for at most 5 epochs, because it only checks that the notebook runs. *Source: session notes.*

**2.2 Joint 1 did not learn (Solved).**
With Xavier starting weights the loss barely moved, so the paper's rule (×0.7 whenever the loss does not fall) cut the learning rate from 0.0013 to about 0.00005 by epoch 25.

*Was it the data?* No. The same network and frames learned with other learning rates (one seed, session notes):

| Learning rate | Epochs | Training error | Held-out error, balanced |
|---|---|---|---|
| Paper's rule | 100 | 43.4 % | 51.0 % |
| Constant 0.001 | 75 | 6.5 % | 11.7 % |
| Constant 0.005 | 41 | 0.9 % | 7.7 % |
| Adam, 0.001 | 14 | 0.6 % | 4.6 % |

*Which open setting fixes it?* 25 trials on joint 1 with the paper's rule, judged on training error only ([all trials](../results/tables/02_open_settings_joint01.csv)):

| Setting | Seeds | Training error | Epochs |
|---|---|---|---|
| Xavier; update every 1, 4, 8, 24 or 128 frames | 1 each | 43.4–43.5 % | 100 |
| Weights within ±0.05 or ±0.1 | 1 each | 49.9–50.5 % | 100 |
| Weights within ±0.3, ±0.4, ±0.5 or ±0.7 | 3 each | 0.5–1.0 % | 19–34 |
| Max pooling, Xavier | 3 | 0.6–0.8 % | 3–6 |

The paper draws weights from U(−*a*, *a*) without giving *a*, so a wider range agrees with it. Changing the pooling would not.
After entry 2.5 the choice was ±0.3:

| Joint 1 | Xavier | ±0.5 | **±0.3 (used)** |
|---|---|---|---|
| Epochs | 100 | 26 | **31** |
| Training error | 43.4 % | 0.88 % | **0.98 %** |
| Held-out error, balanced | 51.0 % | 9.9 % | **5.4 %** |

**2.3 Overfit check (Solved).**
Memorising 64 frames reached only 96.9 % after 500 epochs (98 % required), for the same reason as 2.2. The limit was raised to 1,500 epochs and the 98 % kept.
With Xavier weights it then passed at epoch 997; with ±0.3 it needs 37.

**2.4 Skipped batches (Solved).**
The training loop skipped every batch of one frame, so updating after each frame would have trained nothing. Only a leftover single frame is skipped now, and a test covers it.
It was found before the update-frequency trials, so they are not affected.

**2.5 Saturated units (Solved).**
±0.5 was chosen first, but 65–67 % of the second convolution's outputs then started saturated, above the 50 % limit of our own check.
The limit was not loosened. ±0.3 passes it: 30 % at the start and 38 % after training.

**2.6 Training time (Solved).**
One epoch takes 1.2 s with 12 CPU threads and 1.0 s with 4, so extra threads do not help.
Three processes with 3 threads each trained the 27 remaining joints, plus the repeat below, in 471 s. One at a time was estimated at 20 to 25 minutes.
Joint 1 trained again this way had the same epochs and training error, with weights within 0.000001. *Source: session notes.*

**2.7 Gap to the paper's training error (Accepted).**
All 30 joints were trained again with max pooling and nothing else changed (one seed):

| Mean over 30 joints | Average (main) | Max (check) | Paper |
|---|---|---|---|
| Training error | 0.84 % | 0.83 % | 0.54 % |
| Joints reaching 1 % | 29 | 30 | |
| Held-out error, balanced | 9.8 % | 12.4 % | |
| Held-out error, real mix | 10.5 % | 12.8 % | |
| Localization | 30 of 30 | 30 of 30 | |
| False alarms | 23 of 900 | 19 of 900 | |

Pooling does not explain the gap. Training stops as soon as a joint gets below 1 %, so most joints end just under it.
Average pooling stays the main replication. The ±0.3 range was chosen with average pooling, which may favour it.
*Source: [comparison table](../results/tables/02_pooling_comparison.csv).*

**2.8 Held-out error (Open).**
Mean training error is 0.84 % but held-out error is 9.8 %, from 2.4 % (joint 28) to 20.5 % (joint 30).
Precision on the real 1:30 mix is 0.26, because undamaged frames are 30 times more common.
Nothing was tuned on this, since P1's held-out frames are its test set. P1 is also the optimistic protocol; notebook 03 (P2) is the stricter test.
*Later result (3.3):* the split is not the cause. The networks overfit, and more training frames lower the error. Notebook 05 searches settings that may help further.
*Source: [metrics per joint](../results/tables/02_joint_metrics.csv).*

**2.9 False alarms (Open).**
The networks of joints 2, 29 and 30 call the undamaged frame damaged:

| PoD on the undamaged frame (limit 0.5) | Joint 2 | Joint 29 | Joint 30 |
|---|---|---|---|
| Average pooling | 0.70 | 0.76 | 0.59 |
| Max pooling | 0.57 | 0.67 | 0.45 |

With average pooling, 8 of the 23 false alarms are these joints confusing the recordings U, D2, D29 and D30.
Loosening may change the signal little there, or the recordings may share test conditions. Neither has been tested.
*Source: [PoD map](../results/tables/02_pod_map.csv).*

**2.10 Joint 25 (Accepted).**
It stopped at 100 epochs with 1.22 % training error, after its learning rate had fallen to 0.00012. With max pooling it reached the target in 19 epochs.

## Phase 3: P2 and the centralized network

Notebook 03 has trained all 30 joints on real data (Colab, Tesla T4, one seed). Notebook 04 has only been tested on synthetic data.
Unless an entry says otherwise, its numbers come from synthetic data and say nothing about performance on QUGS. *Source: session notes, unless a file is linked.*

Two questions from phase 2, answered on real data by [notebook 03](../notebooks/03_p2_replication.ipynb):

- *Does held-out error rise under P2 (2.8)?* No. It fell from 9.8 % to 7.6 % (balanced), and in 28 of 30 joints. Entry 3.3 explains why this does not make P2 the easier test.
- *Do joints 2, 29 and 30 still raise false alarms (2.9)?* Yes. Their PoD on the undamaged frame is 0.61, 0.67 and 0.55.
  P2 has 12 false alarms against 23 under P1, and all 12 also occurred under P1. All 30 damaged recordings are localized under both.
  Every damaged joint has a PoD of at least 0.85 and no undamaged one exceeds 0.72, so the 0.5 limit decides here. It stays at 0.5 as proposed.

**3.1 Settings of the centralized network (Open until the real run).**
The plan was to change only the input and output layers. Trials used an easy synthetic task: noise in all 30 sensors plus a clear 90 Hz tone in the damaged joint's sensor,
with 240 training frames per class. A simple rule (the sensor with the most 90 Hz energy) scores 100 %, so labels and sensors line up. Guessing gives 96.8 % error.

| Training | Loss | Activation | Starting weights | Epochs | Training error | Validation error |
|---|---|---|---|---|---|---|
| Paper's rule | squared error | tanh | ±0.1 | 20 | 90.6 % | 97.0 % |
| Paper's rule | squared error | tanh | ±0.2 | 9 | 93.9 % | 96.7 % |
| Adam, 0.001 | cross-entropy | ReLU | He | 7 | 96.8 % | 96.8 % |
| Adam, 0.001 | cross-entropy | tanh | Xavier | 8 | 53.2 % | 96.0 % |
| Adam, 0.001 | cross-entropy | tanh | ±0.1 | 7 | 0.6 % | 11.0 % |
| **Adam, 0.001 (used)** | **squared error** | **tanh** | **±0.1** | **6** | **0.6 %** | **1.4 %** |

The first and last rows were run with two seeds. The other last-row run had 3.6 % validation error after 8 epochs. The other rows have one seed.
Runs were cut off after 1.5 to 3.5 minutes, so the paper's rule might still learn with many more epochs.

- *Chosen:* the setting closest to the paper that learned. Only the optimizer and the range of the starting weights change, besides the layer sizes.
- *Why not ±0.3 as for the joints:* the first convolution now adds up 30 sensors. Already at ±0.2 the first loss is 3.2 instead of about 1.
- *With few frames it only memorizes:* with 100 frames per class, validation stayed at chance for the paper's rule (±0.1) and for Adam with Xavier weights. The real set has 1,636 per class.
- *If it fails on real data:* the settings may be changed using the validation frames of Dataset A, never Dataset B.

*Source: [configs/central.json](../configs/central.json).*

One idea about entry 2.2 was tested and **not confirmed**. A tanh network with zero biases is an odd function, so we suspected the missing biases of Xavier starts.
On a synthetic two-class task (15 epochs, one seed), the size of the weights mattered more:

| Weights | Zero biases | Random biases (±0.3) |
|---|---|---|
| Xavier | 43.6 % error | 50.1 % error |
| ±0.3 | 14.9 % error | 3.8 % error |

**3.2 A weak class can hide (Solved).**
Training stops at 1 % error over all 31 classes, and that allows up to 31 % errors in a single one.
In a trial that reached the target, only 73 % of the undamaged frames were recognized. Those errors are false alarms, so notebook 04 prints the undamaged class and the three weakest classes.

**3.3 P1 against P2 (Solved).**
P2 trains on 1,636 frames per class and P1 on 1,024, because the split is 80/20 instead of 50/50.
A higher held-out error under P2 would have pointed to the split, but it came out lower, which could simply come from more data.
Section 10 of notebook 03 therefore trains P2 again with 1,024 frames per class. From P1 to that run only the split changes, and from that run to the main P2 run only the training size.

Held-out error on the balanced mix, all 30 joints on real data, one seed:

| Step | Mean change (points) | Standard error | Joints with a higher error |
|---|---|---|---|
| Split: P1 to P2, 1,024 frames per class | −0.17 | 0.22 | 16 of 30 |
| Training size: P2, 1,024 to 1,636 frames per class | −2.04 | 0.30 | 2 of 30 |
| Both together | −2.22 | 0.37 | 2 of 30 |

The lower error under P2 therefore comes from the training data. The split in time is not measurably harder than the random one within these recordings.
This says nothing about a new recording, because both splits train and validate on the same ones.
Joints with a high error gain most from more data: joints 6 and 30 by 5.8 points each, joint 25 by 4.4.
False alarms fall from 21 to 12 with more data. The same 12 appear in all three runs, so they do not depend on which frames were used for training. The runs share their starting weights, so other seeds still have to confirm this.
*Source: [steps](../results/tables/03_split_and_size_steps.csv), [comparison](../results/tables/03_split_and_size_comparison.csv).*

**3.4 Training time of the centralized network (Open until the real run).**
One weight update takes 18 ms with 8 threads and 29 ms with 4 on the laptop, and an epoch has 2,114 updates.
That gives about 45 to 75 s per epoch and up to 2 hours for 100 epochs, so this run belongs on a Colab GPU. The frames themselves are built from the real cache in 11 s and need 1 GB of memory.

**3.5 Cache on Google Drive (Solved).**
Each joint reads 31 separate parts of the 1 GB array. On Colab the array is copied from Drive to the local disk first. A test covers the copy, and it worked in the Colab run.

**3.6 Comparing laptop and Colab (Solved).**
Notebook 03 compares joint 1's training loss on both machines. The first limit was 5 %, but on a synthetic task another seed already differs by only 1.5 to 1.9 % in the first epoch.
Rounding differences changed the loss by about 0.001 % after 12 epochs, so the limit is now 0.5 % over the first 10 epochs.
On real data, joint 1 passed with a difference that rounds to 0.00 %.
