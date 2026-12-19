# Project Proposal: Decentralized 1D CNNs for Damage Detection and Localization on the QUGS Benchmark

**DI 504: Foundations of Deep Learning** · Umair Naeem

## 1. Problem and dataset

**Problem.** The goal is to detect and localize loosened bolted connections in a steel frame directly from raw acceleration, without hand-crafted features. Following [1], each of the 30 joints gets its own binary 1D CNN (damaged vs undamaged) that sees only the signal from its own sensor. The share of a recording's frames that a joint's CNN labels "damaged" is that joint's **probability of damage (PoD)**. The joint with the highest PoD localizes the damage.

**Dataset.** The Qatar University Grandstand Simulator (QUGS) benchmark [1], [4]:

- **Structure and sensors.** A 4.2 m × 4.2 m laboratory steel frame (8 girders, 25 filler beams, 4 columns) with 30 bolted beam-to-girder joints. Each joint carries one uniaxial accelerometer.
- **Collection.** A modal shaker applies 0–512 Hz band-limited white noise. There are 31 scenarios: the undamaged frame, and bolts loosened at one of the 30 joints. Each is recorded for 256 s at 1024 Hz, giving 262,144 samples per channel. The whole campaign was run twice, giving two independent sets, **A** and **B**.
- **Size.** Each set has 31 text files of about 90 MB, each with a timestamp column and 30 acceleration columns in m/s². That is about 244 M samples per set: roughly 2.8 GB as text, or 0.98 GB as float32.
- **Samples.** 128-sample frames give 2,048 frames per signal. For each joint and set, that means 2,048 damaged frames and 61,440 undamaged ones.

## 2. Literature review

**[1] Abdeljaber et al. (2017): the paper replicated here.** *Data and preprocessing:* uses this dataset. For each joint, the signals are cut into 128-sample frames, undamaged frames are randomly undersampled to the damaged count, and each frame is scaled to [−1, 1]. Half of the frames (1,024 per class) are used for training. *Model and training:* each joint has a compact "adaptive" 1D CNN with two convolution layers (64 and 32 neurons, kernel 41, subsampling 2, the last layer reduced to one value per neuron) and two fully connected layers of 10 neurons. It is trained by backpropagation on mean squared error (MSE). The learning rate starts at 0.001, grows 5 % when the training error falls and shrinks 30 % otherwise, and training stops at 1 % training error or 100 iterations. The configuration was set by trial and error. *Results:* the mean training error is 0.54 %. In PoD maps for 24 cases, every single damage is localized, but two of the five double-damage cases are not fully resolved. A 1-s signal is classified in 22 ms. No other model is compared. *Critique:* although each CNN is a binary frame classifier, its frame-level performance is reported only as training error, and the test cases are judged visually from PoD heat maps. No held-out accuracy, precision, recall, false-positive or false-negative rates, ROC-AUC or confusion matrices are given, even though the frame outputs would allow them. Generalization is therefore not quantified. *Code:* the data, a C++ 1D-CNN application and MATLAB scripts are public. The scripts shuffle a recording's frames before the train/test split, so training and test frames come from the same 256-s run.

**[2] Avci et al. (2021): review.** Surveys vibration-based damage detection, from classical parametric and non-parametric methods to machine learning and deep learning. It argues that hand-crafted feature-and-classifier pipelines are structure-specific and costly, while compact 1D CNNs learn from raw signals, train easily and run in real time on limited 1D data. It presents [1] and [3] as the 1D CNN approach on QUGS, and names the scarcity of damaged-state data from real structures as a main open problem.

**[3] Avci et al. (2018): wireless extension.** Applies the same decentralized scheme to the same structure, using triaxial wireless sensors under ambient vibration, which avoids transferring and synchronizing data across the sensor network. It uses raw signals without filtering, and studies which axis carries the most damage information. It still identifies and localizes damage with much smaller CNNs (two convolution layers of 4 neurons, two fully connected layers of 5), built with the same public application as [1].

**Code and focus.** Besides the authors' tools, an unofficial Keras notebook trains one centralized 1D CNN on all 30 channels of Dataset A (31 classes). It reports about 0.90 accuracy, but picks its checkpoint on the test set. I implement [1] from scratch in PyTorch. Paper [3] motivates searching much smaller models.

## 3. Solution strategy

1. **Data.** Parse the 62 text files into float32 arrays and check them: missing values, sampling rate and channel statistics. Show raw and normalized frames, and compare the spectra of damaged and undamaged joints.
2. **Preprocessing as in [1].** Group the signals by joint, cut them into 128-sample frames, undersample the undamaged frames, and scale each frame to [−1, 1].
3. **Protocols.** *P1* repeats [1] for comparability: Dataset A with a random 50/50 frame split. *P2* is the main protocol: train on A, holding out the last 20 % of each recording for early stopping and tuning, then test once on B, an independent repeat recording.
4. **Baselines.** *Replication of [1] in PyTorch:* 30 CNNs with the paper's layer sizes, MSE loss, adaptive learning rate and stopping rule. The activation and pooling type, which the paper does not report, are taken from the authors' released configuration; failing that, they are tuned. *Centralized 1D CNN:* one model on all 30 channels with 31 outputs, trained under P2, to test whether one model per joint actually helps localization.
5. **Improvement: Optuna [5].** [1] lists optimizing its configuration as future work. A TPE sampler with a median pruner searches over frame length (128–512), convolution depth, filters, kernel size, pooling, fully connected width, activation, dropout, batch normalization, loss (MSE or cross-entropy), optimizer (the paper's rule or Adam), learning rate and batch size. One configuration is shared by all 30 joints. The objective is mean validation macro-F1, reported joint by joint so that weak trials are pruned early. Dataset B is never used during the search.
6. **Metrics, computed once on B.** *Frame level,* on unseen data, per joint and averaged: accuracy, precision, recall (sensitivity), F1, ROC-AUC, false-positive and false-negative rates, and confusion matrices. These fill the reporting gap in [1]. *Structure level:* the 31 × 30 PoD map; localization accuracy (the damaged joint has the highest PoD); false alarms (undamaged joints with PoD > 0.5); and inference time. Results are reported as mean ± SD over 3 seeds, with an ablation of paper vs tuned settings, loss and frame length.
7. **Scope.** The double-damage cases in [1] are not public, so evaluation covers the 31 published scenarios. Training runs on a local GTX 1650 Ti. A paper-size CNN has about 87 k parameters.
## References

[1] O. Abdeljaber, O. Avci, S. Kiranyaz, M. Gabbouj, and D. J. Inman, "Real-time vibration-based structural damage detection using one-dimensional convolutional neural networks," *J. Sound Vib.*, vol. 388, pp. 154–170, 2017, doi: 10.1016/j.jsv.2016.10.043.

[2] O. Avci, O. Abdeljaber, S. Kiranyaz, M. Hussein, M. Gabbouj, and D. J. Inman, "A review of vibration-based damage detection in civil structures: From traditional methods to machine learning and deep learning applications," *Mech. Syst. Signal Process.*, vol. 147, Art. no. 107077, 2021, doi: 10.1016/j.ymssp.2020.107077.

[3] O. Avci, O. Abdeljaber, S. Kiranyaz, M. Hussein, and D. J. Inman, "Wireless and real-time structural damage detection: A novel decentralized method for wireless sensor networks," *J. Sound Vib.*, vol. 424, pp. 158–172, 2018, doi: 10.1016/j.jsv.2018.03.008.

[4] Structural Dynamics Team, "A new experimental benchmark problem for vibration-based structural health monitoring (SHM)," 2018. [Online]. Available: https://www.structuralvibration.com/benchmark/

[5] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, 2019, pp. 2623–2631, doi: 10.1145/3292500.3330701.
