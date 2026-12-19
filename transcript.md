# Presentation script: Finding the loose bolt from raw vibration

**Total: about 9:45** (about 1,200 words at a speaking pace of 130 words per minute).

The course guideline caps the talk at **8 minutes**. If you need 8 minutes, see the note at the end.

Each slide has its time, a short script to memorize, and **keywords** to hold onto. Bold words are the ones to stress.

---

## Slide 1: Title (0:15)

Hello. I'm Umair Naeem. My project is about finding **loosened bolts** in a steel structure, using **raw vibration data** and **deep learning**. I replicate a 2017 paper, then improve it.

**Keywords:** loosened bolts · raw vibration · deep learning

---

## Slide 2: A loose bolt barely changes the signal (0:40)

Loose bolts are hard to see, and they let damage spread. **Structural health monitoring** tries to catch them from sensor data.

Classical methods need features designed by hand for one structure. That is slow and costly.

So my input is the **raw acceleration** at one joint. My output is two things: is that joint **damaged**, and if so, **which joint**.

*Point to the bottom signals.* These frames come from undamaged and damaged joints, and by eye they look the same. So we let the network learn the features.

**Keywords:** hard to see · raw acceleration · damaged? · which joint?

---

## Slide 3: One binary CNN per joint, voting by frames (0:50)

We have **thirty joints**, so we train **thirty small CNNs**, one per joint. Each CNN sees only its own sensor.

*Point to the diagram.* Recordings from the undamaged structure and from each damaged case are grouped by joint, cut into frames, shuffled and balanced, normalized, and used to train one CNN per joint.

At test time, each CNN labels frames **damaged** or **undamaged**. The share of damaged frames is its **probability of damage, PoD**.

*Point to the blue card.* The joint with the **highest PoD** is our predicted location.

**Keywords:** one CNN per joint · frames · PoD · highest PoD = location

---

## Slide 4: From hand-made features to compact 1D CNNs (1:30)

*Point to the tree on the left.*

Here is where this work sits. The first split is **local** versus **global**.

**Local methods** check one spot at a time, with tools like ultrasonic testing or radiography. You have to reach each spot.

**Global methods**, also called **vibration-based**, look at how the whole structure vibrates. Our method is in this group.

Global methods split two ways.

**Parametric methods** assume a model of the structure, with physical parameters like stiffness and mass. Damage shows up as a change in those parameters. They need a good model, and that is costly.

**Nonparametric methods** skip the physical model. They work straight from the measured signals and ask whether they look different from the healthy state.

Each family has an **other methods** branch and an **ML-based** branch.

The tree calls this branch **ML-based**, but our method is **deep learning**. Deep learning is a different kind of machine learning. It learns directly from the **rawest, most voluminous data**, with no hand-made features and no physical model. So I call our method an **AI-based** method, in the **nonparametric** branch.

*Point to the two cards on the right.* The review says compact 1D CNNs are the practical choice for raw signals. The wireless follow-up showed that much smaller CNNs still work. That's why I search the architecture, rather than copy it.

**Keywords:** local vs global · parametric = physical model · nonparametric = no model · ML-based vs AI-based · deep learning = raw, voluminous data · input-output vs output-only · compact 1D CNNs

---

## Slide 5: A small "adaptive" 1D CNN per joint (1:00)

*Point to the table.* This is the model from the paper. The input is one **128-sample frame**, scaled between minus one and one.

There are **two convolution layers**, with **64** and then **32** neurons. Each uses **filter size 41** and **subsampling by two**.

The features then go to **two dense layers of 10 neurons**, and a **classification output**. The whole model has about **87 thousand parameters**.

*Point to the training card.* It's trained by **backpropagation on mean squared error**. The learning rate rises 5 percent when error falls, and drops 30 percent otherwise. Training stops at 1 percent training error, or after 100 iterations.

The paper chose all of this **by trial and error**. That's what our Optuna search revisits.

**Keywords:** 128 samples · 64, then 32 filters · filter 41 · 2 dense layers of 10 · 87k parameters · trial and error

---

## Slide 6: Strong results, judged by eye (1:00)

*Point to the heat maps.* The paper shows results as **heat maps**. Red means a **high probability of damage**.

Case 1 is undamaged. Cases 2 to 4 are single damages, and the red spot sits on the damaged joint.

The paper reports **0.54 percent** mean training error, and it localizes every single damage. It takes **22 milliseconds** to classify one second of signal.

*Point to the right card.* But these results are judged by eye. Nothing held out was measured. There are **no precision, recall, F1, or ROC-AUC** numbers, and **no confusion matrix**. Training and test frames come from **the same recording**, and there's **no baseline model**.

So the results look convincing, but we don't know how well they generalize. Closing that gap is the core of this project.

**Keywords:** heat maps · judged by eye · no held-out metrics · same recording · no baseline

---

## Slide 7: QUGS, a lab frame shaken 62 times (0:45)

*Point to the four cards.* The dataset is the **QUGS benchmark**, from Qatar University.

It's a steel frame about **four by four meters**, with **thirty bolted joints**. Each joint has **one accelerometer**. A shaker drives the frame with random noise from **0 to 512 hertz**.

There are **31 scenarios**: the undamaged frame, and one scenario for each joint with loose bolts. Each recording lasts **256 seconds** at **1024 hertz**.

*Point to the blue card.* The whole campaign was **run twice**. We call these **set A** and **set B**. They are independent repeats, not one recording split in two.

**Keywords:** QUGS · 30 joints · 31 scenarios · 256 s at 1024 Hz · set A and set B

---

## Slide 8: From 2.8 GB of text to balanced frames (0:40)

*Point to the table.* Each set has **31 text files** of about 90 megabytes each. That's about **244 million samples**. As text, it's **2.8 gigabytes**. As float32, it's about one gigabyte.

Each signal gives **2,048 frames** of 128 samples. For each joint, that's **2,048 damaged** frames against **61,440 undamaged** frames, about **one to thirty**.

*Point to the bottom flow.* So we parse once and cache, group by joint, cut into frames, **undersample the undamaged frames**, and scale each frame to between minus one and one.

**Keywords:** 31 files · 244 million samples · 2,048 frames · 1:30 imbalance · undersample

---

## Slide 9: Two protocols, two baselines (0:50)

*Point to the top bar.* **P1** repeats the paper: a random fifty-fifty split of set A. We keep it only so our numbers are comparable.

*Point to the second bar.* **P2** is our main protocol. We train on set A, with the **last 20 percent** of each recording held out for validation and early stopping. Then we test **once** on **set B**, which training and tuning never see.

*Point to the two cards.* **Baseline 1** is our PyTorch replication of the paper. **Baseline 2** is one centralized CNN that sees all 30 channels and predicts 31 classes. It tests whether one model per joint actually helps.

**Keywords:** P1 for comparison · P2 is the real test · validation is the last 20 percent · test once on B · two baselines

---

## Slide 10: GPU training makes a real search affordable (1:05)

*Point to the left column.* First, **GPU training**. The paper used a C++ application on a laptop CPU. We use **PyTorch with CUDA** on an **NVIDIA GTX 1650 Ti**. The thirty small models train in batches, which makes a search affordable.

We'll report training time per joint, and inference time per second of signal, against the paper's **22 milliseconds**.

*Point to the table on the right.* Second, **Optuna hyperparameter search**. The paper lists optimizing its settings as future work. We search frame length, convolution depth and filters, filter size, pooling, dense width, activation, dropout, batch normalization, loss, optimizer, learning rate and batch size.

The sampler is **TPE**, with a **median pruner**. One configuration is shared by all 30 joints. We optimize **mean validation macro-F1**, joint by joint, so bad trials stop early. **Set B is never used** during the search.

**Keywords:** NVIDIA GPU · PyTorch with CUDA · Optuna · TPE sampler · median pruner · one config for 30 joints · macro-F1 · B never used

---

## Slide 11: Metrics the paper never reported (0:40)

*Point to the left table.* At the frame level, on set B, per joint and averaged, we report **accuracy, precision, recall, F1, ROC-AUC**, false-positive and false-negative rates, and **confusion matrices**.

*Point to the right table.* At the structure level, we report the **31 by 30 PoD map**, **localization accuracy**, meaning is the damaged joint ranked highest, **false alarms** above a PoD of 0.5, and **inference time**.

Every result is **mean plus or minus standard deviation over three seeds**.

**Keywords:** frame level · structure level · localization accuracy · false alarms · mean ± SD over 3 seeds

---

## Slide 12: Replicate, test honestly, then improve (0:30)

Where we stand: the plan and environment are ready, and we have **no results yet**.

The timeline: parse and analyze the data, then the P1 replication, then P2 with the centralized baseline, then the Optuna search, then one final test on set B. The report is due **17 January 2027**.

In one line: **replicate the paper, test it honestly on an independent recording, and improve it** with Optuna and fuller metrics.

Thank you. Questions?

**Keywords:** no results yet · timeline · replicate, test, improve

---

## Slide 13: References (not presented)

Leave this slide up during questions. It is not part of the speaking time.

---

## Timing summary

| Slide | Time | Cumulative |
|---|---|---|
| 1 Title | 0:15 | 0:15 |
| 2 Problem | 0:40 | 0:55 |
| 3 Formulation | 0:50 | 1:45 |
| 4 Literature | 1:30 | 3:15 |
| 5 Adaptive CNN | 1:00 | 4:15 |
| 6 Results | 1:00 | 5:15 |
| 7 QUGS | 0:45 | 6:00 |
| 8 Pipeline | 0:40 | 6:40 |
| 9 Protocols | 0:50 | 7:30 |
| 10 GPU and Optuna | 1:05 | 8:35 |
| 11 Metrics | 0:40 | 9:15 |
| 12 Status | 0:30 | 9:45 |

**If you need 8 minutes:** this script runs 9:45, so you must save 1:45. Cut these, which saves exactly that:

- Slide 4, literature: 1:30 → 0:50 (keep the tree and the two families; skip the wireless card)
- Slide 5, adaptive CNN: 1:00 → 0:40 (skip the training details)
- Slide 6, results: 1:00 → 0:45
- Slide 9, protocols: 0:50 → 0:35
- Slide 10, GPU and Optuna: 1:05 → 0:50
