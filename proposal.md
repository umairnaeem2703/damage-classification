# Project Proposal: 1D CNN vs LSTM vs GRU for Damage-State Classification on the Z24 Bridge

**DI 504: Foundations of Deep Learning** · Umair Naeem

## 1. Problem and dataset

**Problem.** Structural health monitoring tries to tell from vibration recordings whether a structure is damaged, and how. This project frames it as **17-class classification**: given a multichannel acceleration window recorded on a bridge, predict its damage state. Three standalone models of similar size (about 17k to 22k parameters) are compared: a **1D CNN**, an **LSTM** and a **GRU**. The comparison covers test performance and training cost and behaviour (time per epoch, convergence, seed-to-seed stability, GPU memory).

**Dataset.** The Z24 bridge in Switzerland was a post-tensioned concrete box-girder bridge with spans of 14, 30 and 14 m. Before it was demolished in 1998, the Progressive Damage Tests applied 17 states one after another [4]:
- 3 reference (undamaged) measurements;
- pier settlement of 20 to 95 mm, and foundation tilt;
- concrete spalling, a landslide and failure of concrete hinges;
- failure of anchor heads and rupture of tendons.

In each state, ambient vibration was recorded in **9 setups** of about 11 minutes each, at **100 Hz**. I use only the 5 **reference sensors**, which stay fixed across setups, and build the inputs directly from KU Leuven's raw files. Each recording is cut into 10 non-overlapping windows of 6,500 samples. This gives **1,530 samples** (90 per class) of shape `(5, 6500)`, about 199 MB in total. A setup-held-out split assigns 6 setups per class to training, 1 to validation and 2 to test: **1,020 / 170 / 340** samples. The test set therefore contains unseen recordings of the same states, and it is used only once.

## 2. Literature review

**[1] Le-Xuan et al. (2024), Z24, 1DCNN-LSTM-ResNet.**
- **Data.** The same dataset and the same 5 reference sensors, with 16 states: 720 samples of 8,000 points, split 70/30. No filtering or normalization is described.
- **Model.** A TensorFlow hybrid of about 5.1 M parameters: a Conv1D + BatchNorm stem, residual and dilated residual blocks, an LSTM, and shortcut paths, followed by global pooling and a softmax layer. Trained with Adam for 100 epochs.
- **Metrics and baselines.** Per-class precision, recall and F1, accuracy, and confusion matrices, all on the validation set. Reported accuracies: 1DCNN 78.7 %, LSTM 79.3 %, CNN-LSTM 80.6 %, the proposed model 81.5 %.
- **Code.** A GitHub repository holds the model script only.
- **Limitations.** There is no separate test set, the results come from a single run, and the gaps between models are 1 to 3 points on 216 samples.

**[2] Le-Xuan et al. (2025), ResUNet4T.**
- **Data.** A U-Net-style residual encoder–decoder (about 9.5 M parameters) is tested on displacements simulated from a finite-element model of the Cua Rao railway bridge: 11 stiffness-reduction scenarios, 28 channels at 1,000 Hz.
- **Preprocessing.** Min–max normalization, then augmentation by noise, reversal, cropping, warping and shifting, giving 557 samples. These are then split 70/15/15.
- **Results.** Adam, 100 epochs. Test accuracy is 0.786 for the 1DCNN, 0.798 for the LSTM, 0.833 for the 1DCNN-LSTM and 0.881 for ResUNet4T. Training times are 340, 571, 921 and 693 s.
- **Code and data.** No code is published, and the data is available on request.
- **Caution.** Augmentation happens before the split, so near-duplicate samples can end up in different subsets.

**[3] Choe et al. (2021), LSTM vs GRU.**
- **Data.** Damage localization on the blades of a simulated floating offshore wind turbine: 11 classes and 1,320 runs, with z-score normalized accelerations (2 to 12 channels, 500 to 900 steps).
- **Preprocessing.** Wavelet features and wavelet denoising were tested, and both lowered accuracy.
- **Models.** Single-layer LSTM, single-layer GRU, BiLSTM and stacked BiLSTM, built in MATLAB, with batch size 50, a tuned learning-rate schedule and 8-fold cross-validation.
- **Results.** The single-layer GRU was best: 91.7 % cross-validated accuracy, against 0.640 for the LSTM and 0.848 for the stacked BiLSTM. A second GRU layer made it overfit.
- **Code and data.** No public code; available on request.
- **Caution.** Overlapping windows from the same run may appear in both training and validation folds.

**Focus.** None of the three papers has a full public code base, and I do not reproduce any of them. Paper [1] provides the task and the sensors, and paper [3] motivates including a GRU. My contribution is a fair, leakage-free comparison. The papers' numbers are used as context only, because their splits and classes differ from mine.

## 3. Solution strategy

1. **Data.** Build the dataset from the raw files, audit it (class counts, non-finite values, duplicates, spike and flat-line flags, power spectral density), and make the setup-held-out split.
2. **Normalization.** Remove each window's mean and divide by its RMS. Then standardize each channel with statistics from the training split only.
3. **Baselines.** A majority-class predictor and a logistic regression on 45 spectral features. The logistic regression already reaches 0.722 validation macro-F1, so the task is learnable but not saturated.
4. **Models** (PyTorch), each ending in the same small dense head:
   - a 2-layer 1D CNN on the raw `(5, 6500)` input;
   - an LSTM and a GRU on a lossless reshape of the input into 260 steps × 125 features.
5. **Training and hyperparameter search.**
   - Adam, batch size 16, gradient clipping at norm 1.0, early stopping on validation macro-F1.
   - Grid search over learning rate {1e-3, 3e-4} × dropout {0, 0.3} × 3 seeds, giving 36 runs.
   - Training runs on the local GPU (GTX 1650 Ti, 4 GB VRAM) or on Google Colab cloud GPUs, with the same code and configuration, so the two environments give comparable results. Timing and memory figures are reported per environment.
6. **Hyperparameter optimization with Optuna.**
   - Optuna's TPE sampler searches learning rate (log-uniform) and dropout over a wider range than the grid, using validation macro-F1 as the objective.
   - Each model (CNN, LSTM, GRU) gets its own study with a fixed trial budget, so each is tuned separately.
   - The best Optuna setting is compared with the grid winner on validation macro-F1 only. The test set is not used during the search.
7. **Evaluation (once, on the test set).**
   - Macro-F1, accuracy, per-class F1 and confusion matrices, as mean ± SD over the 3 seeds.
   - Cost: parameters, time per epoch, epochs to the best checkpoint, peak memory.
   - Reporting follows the three papers:
     - Per-class precision, recall and F1, with confusion matrices, as in [1].
     - Test accuracy with training time per model, as in [2], reported next to macro-F1.
     - Means over repeated runs, as in [3]. Here this is mean ± SD over 3 seeds, which addresses the single-run limitation of [1].
     - One final results table with a row per model: test macro-F1, accuracy, parameters, time per epoch, epochs to best, and peak memory.
     - The papers' numbers appear only as context in the discussion, never as a benchmark, because their splits and classes differ.
   - Leakage safeguards, based on the cautions in the papers:
     - The test set is separate from validation, unlike [1], which reports on validation only.
     - No augmentation before the split, unlike [2].
     - Windows from one setup stay in one split, so overlapping windows from the same run never appear in both training and test, unlike [3].
   - Hypotheses, fixed in advance:
     - H1: the recurrent models differ from the CNN.
     - H2: the GRU matches the LSTM at lower cost.
     - H3: cost per epoch is ordered CNN < GRU < LSTM.

**Improvements over the literature.**
- A held-out test set.
- Macro-F1 over multiple seeds.
- A standalone GRU.
- Documented preprocessing of the raw data.
- Cost analysis alongside accuracy.

**Deliverables.** A Jupyter notebook with outputs (raw and processed signals, network definitions, training curves, metrics), the helper scripts, and an IEEE-format report.

## References

[1] T. Le-Xuan, T. Bui-Tien, and H. Tran-Ngoc, "A novel approach model design for signal data using 1DCNN combing with LSTM and ResNet for damaged detection problem," *Structures*, vol. 59, Art. no. 105784, 2024, doi: 10.1016/j.istruc.2023.105784.

[2] T. Le-Xuan, T. Nguyen-Chi, T. Bui-Tien, and H. Tran-Ngoc, "ResUNet4T: A potential deep learning model for damage detection based on a numerical case study of a large-scale bridge using time-series data," *Engineering Structures*, vol. 340, Art. no. 120668, 2025, doi: 10.1016/j.engstruct.2025.120668.

[3] D.-E. Choe, H.-C. Kim, and M.-H. Kim, "Sequence-based modeling of deep learning with LSTM and GRU networks for structural damage detection of floating offshore wind turbine blades," *Renewable Energy*, vol. 174, pp. 218–235, 2021, doi: 10.1016/j.renene.2021.04.025.

[4] J. Maeck and G. De Roeck, "Description of Z24 benchmark," *Mechanical Systems and Signal Processing*, vol. 17, no. 1, pp. 127–131, 2003, doi: 10.1006/mssp.2002.1548.
