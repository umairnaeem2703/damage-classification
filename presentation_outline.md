# Presentation Outline: Decentralized 1D CNNs for Bolt-Loosening Detection on QUGS

**DI 504 project presentation** · Umair Naeem · 12 slides · target 9:45, hard stop 10:00

**Audience:** graduate students and the professor of an intro deep learning course. They know CNNs, losses and train/test splits. They don't know structural health monitoring (SHM), so the domain gets one plain-language slide, and the deep learning parts can be technical.

**Figure sources:**
- **[A17]** Abdeljaber et al. 2017, *1D CNNs on Bolts* (the paper being replicated)
- **[R21]** Avci et al. 2021, *Main review*
- **[own]** a diagram to make, since no paper has a suitable figure

There are no preliminary results yet. Slides 9–12 cover the plan, the improvements and the timeline instead.

---

## Part 1: Problem (≈2:00)

### Slide 1: Title (0:15)
- Title, name, course, date
- One-line hook: "Find the loose bolt from raw vibration, using one small CNN per joint"
- **Figure:** [A17] Fig. 2, the instrumented QUGS steel frame, as a background or side image

### Slide 2: Problem: why loose bolts, and why deep learning (0:50)
- Loose bolts in steel connections are hard to see and spread damage over time. SHM aims to catch them from sensor data.
- Classical vibration methods depend on hand-made features (modal parameters, frequency responses), which are specific to each structure and costly to design.
- **Task:** input is the raw acceleration at a joint. Output is whether the joint is damaged, then which joint.
- **Figures:** [A17] Fig. 9 (photos of an undamaged vs a damaged joint) and [A17] Fig. 1 (their acceleration signals look almost the same, which motivates learned features)

### Slide 3: Formulation: decentralized CNNs and the probability of damage (0:55)
- 30 joints get 30 binary 1D CNNs. CNN *j* sees only sensor *j*'s signal.
- Each signal is cut into 128-sample frames, and each frame is classified damaged or undamaged.
- **PoD** (probability of damage) of joint *j* = the share of a recording's frames labelled damaged. The joint with the highest PoD is the predicted location.
- Why decentralized: each sensor works on its own, so it scales to wireless sensor networks.
- **Figure:** [A17] Fig. 8 (data generation and training of the per-joint CNNs), or [R21] Fig. 44 (training on the left, PoD computation on the right; the clearer single image)

---

## Part 2: Literature and benchmarks (≈2:20)

### Slide 4: Where this sits in the literature (0:45)
- [R21] review: the field moved from parametric and non-parametric methods to machine learning, then to deep learning. Compact 1D CNNs learn directly from raw signals and run in real time.
- Open problem named by the review: real structures give very little damaged-state data.
- [3] Avci et al. 2018 (wireless extension): same structure and scheme with triaxial wireless sensors and much smaller CNNs (4 and 5 neurons). This motivates searching for smaller models.
- **Figures:** [R21] Fig. 4 (classification of damage detection methods), plus a small [R21] Fig. 43 (wireless test setup) for [3]

### Slide 5: The replicated paper [1]: model and training (0:50)
- Preprocessing: 128-sample frames, undamaged frames undersampled to the damaged count, each frame scaled to [−1, 1], 1,024 frames per class for training.
- Adaptive 1D CNN: two convolution layers (64 and 32 neurons, kernel 41, subsampling 2) and two fully connected layers of 10. About 87 k parameters.
- Training: backpropagation on mean squared error, adaptive learning rate (+5 % / −30 %), stop at 1 % training error or 100 iterations. Configuration chosen by trial and error.
- **Figure:** [A17] Fig. 7 (convolution layers of the adaptive 1D CNN)

### Slide 6: Reported benchmarks and the gap (0:45)
- [1] reports 0.54 % mean training error, all 24 single-damage cases localized in PoD maps, and 22 ms to classify a 1-s signal on a CPU (i7-4910MQ).
- Unofficial Keras notebook: one centralized CNN with 31 classes, ≈0.90 accuracy, but the checkpoint was chosen on the test set.
- **The gap (key message):**
  - No held-out frame-level metrics: no precision, recall, F1, ROC-AUC or confusion matrix.
  - Train and test frames come from the same 256-s recording.
  - Results are judged visually from heat maps.
  - No baseline model is compared.
- **Figure:** [A17] Fig. 11 or 12 (PoD distributions for a block of cases), to show what a "visual" result looks like

---

## Part 3: Dataset (≈1:35)

### Slide 7: QUGS benchmark: how the data was collected (0:50)
- 4.2 m × 4.2 m steel frame, 30 bolted beam-to-girder joints, one uniaxial accelerometer per joint.
- A modal shaker applies 0–512 Hz white noise. 31 scenarios: undamaged, plus bolts loosened at one of the 30 joints.
- 256 s at 1024 Hz gives 262,144 samples per channel. The campaign was run twice, giving **two independent sets, A and B**.
- **Figures:** [A17] Fig. 2 (frame) and [A17] Fig. 4 (shaker)

### Slide 8: Dataset at a glance and preprocessing pipeline (0:45)
- Size table:

  | Item | Value |
  |---|---|
  | Files per set | 31 text files, ≈90 MB each |
  | Samples per set | ≈244 M (2.8 GB text, 0.98 GB float32) |
  | Frames per signal | 2,048 (128 samples each) |
  | Per joint, per set | 2,048 damaged vs 61,440 undamaged frames (1:30 imbalance) |

- Pipeline: text → cached float32 → group by joint → 128-sample frames → undersample → scale to [−1, 1].
- **Figure:** [own] a pipeline strip diagram

---

## Part 4: Experimental plan, improvements and metrics (≈3:50)

### Slide 9: Experimental plan: protocols and baselines (1:10)
- **P1, comparability:** Dataset A with a random 50/50 frame split, the same as the paper.
- **P2, main protocol:**
  - Train on A, using the last 20 % of each recording for validation and early stopping.
  - Test **once** on B, an independent repeat recording.
  - B is never seen during training or tuning.
- **Baseline 1:** PyTorch replication of [1], with the paper's layer sizes, MSE loss, adaptive learning rate and stopping rule.
- **Baseline 2:** a centralized 1D CNN with 30 channels in and 31 classes out, trained under P2. It tests whether one model per joint actually helps localization.
- **Figure:** [own] a timeline bar for A (80 % train, 20 % validation) next to B (test), with arrows to the two baselines

### Slide 10: Improvements 1 and 2: GPU training and Optuna search (1:00)
- **NVIDIA GPU training:** the original model was trained with a C++ application on a CPU (i7-4910MQ). Here it is trained in PyTorch with CUDA on a GTX 1650 Ti (4 GB). The 30 small models train in batches, which makes the search affordable. Reported: training time per joint and inference time per 1-s signal, compared with the paper's 22 ms.
- **Optuna hyperparameter search:** the paper lists optimizing its configuration as future work.
  - Search space: frame length 128–512, depth, filters, kernel size, pooling, fully connected width, activation, dropout, batch normalization, loss (MSE or cross-entropy), optimizer (the paper's rule or Adam), learning rate, batch size.
  - TPE sampler and median pruner. One configuration is shared by all 30 joints.
  - Objective: mean validation macro-F1, reported joint by joint so weak trials are pruned early. B is never used.
- **Figure:** [own] a search-space table, or an Optuna loop sketch (sample → train 30 joints → report → prune)

### Slide 11: Improvement 3: evaluation metrics the paper didn't report (1:00)
- **Frame level,** on unseen B, per joint and averaged: accuracy, precision, recall, F1, ROC-AUC, false-positive and false-negative rates, confusion matrices.
- **Structure level:**
  - the 31 × 30 PoD map
  - localization accuracy (is the damaged joint's PoD the highest?)
  - false alarms (undamaged joints with PoD > 0.5)
  - inference time
- **Reporting:** mean ± SD over 3 seeds.
- **Figure:** [own] a two-column "paper reported / we report" checklist, where the left column is mostly empty

### Slide 12: Status, timeline and summary (0:40)
- **Status:** proposal done, environment defined (PyTorch with CUDA 12.6, Optuna), data sources identified. No preliminary results yet.
- **Timeline to the final report on 2027-01-17:**
  1. Parse and analyze the data
  2. P1 replication
  3. P2 and centralized baseline
  4. Optuna search
  5. Final evaluation on B
  6. Report
- **Summary:** replicate [1] → test it honestly on an independent recording → improve it with Optuna and fuller metrics.
- Questions

---

## Timing check

| Part | Slides | Time |
|---|---|---|
| Problem | 1–3 | 2:00 |
| Literature and benchmarks | 4–6 | 2:20 |
| Dataset | 7–8 | 1:35 |
| Plan, improvements, metrics | 9–12 | 3:50 |
| **Total** | **12** | **≈9:45** |

**Course guideline limit: 8 minutes.** To fit 8:00, merge slides 7 and 8 (−0:45) and slides 5 and 6 (−0:40), and cut slide 4 down to [R21] Fig. 4 only (−0:20). That gives 10 slides in ≈8:00.
