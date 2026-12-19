# Q&A prep: audience questions

Short answers for the presentation. Numbers come from `proposal.md`.

## 1. Why do we have to normalize and balance the data?

**Normalize:** each 128-sample frame is scaled to [-1, 1]. Raw accelerations differ in size between joints and recordings, and the network trains more steadily when every input sits in the same range. Scaling also stops a sensor with large amplitudes from dominating the others.

**Balance:** there are about 30 times more undamaged frames than damaged ones (61,440 vs 2,048 per joint and set). If we trained on that raw mix, a model that always says "undamaged" would score about 97 % accuracy and learn nothing useful. Undersampling the undamaged frames to match the damaged count forces the network to learn the difference between the two classes.

## 2. Why one CNN per joint?

- **It gives the location directly.** Each joint's CNN answers one yes/no question: "is this joint loose?" The joint with the highest probability of damage (PoD) is the answer to "where?".
- **Each sensor works alone.** A joint's CNN needs only its own sensor, so no raw data from the other 29 sensors has to be sent to one computer. That is the point of the "decentralized" design and why it suits wireless sensor networks.
- **Each task is simple.** One binary problem on one signal is easier to learn with a small network than one 31-class problem on 30 channels.
- **Trade-off:** a single centralized model can use relations between joints. We test that in Baseline 2 to see whether the per-joint design actually helps.

## 3. What is the test setup? Why does every joint need a sensor if only one bolt is loosened?

**Setup:**
- A 4.2 m × 4.2 m steel frame with 30 bolted joints, each with one accelerometer.
- A shaker applies 0–512 Hz white noise.
- 31 scenarios: the undamaged frame (U), and one file per joint with that bolt loosened (D1–D30). Each recording is 256 s at 1024 Hz.
- The whole campaign was run twice, giving two independent sets, **A** and **B**. We train and tune on A, then test once on B.

**Why every joint has a sensor:** we don't know in advance which bolt will be loose, so every joint needs a sensor to check itself. A loose bolt changes the vibration locally, and the sensor at that joint is where the change should show up most. Each file records all 30 channels, so each joint's CNN gets its own signal from every recording.

**Why two sets:** the paper's random split puts frames from the same 256 s run in both training and testing. Testing on a separate recording (B) shows whether the model works on new data.

## 4. How do you get the PoD from the CNN output?

1. For joint *j*, cut the sensor-*j* signal of a recording into 128-sample frames.
2. The CNN gives each frame a probability of damage between 0 and 1. Using a 0.5 threshold, a frame is "damaged" if the probability is above 0.5.
3. PoD of joint *j* = (number of frames labelled damaged) / (total frames in the recording). It lies between 0 and 1.
4. Repeat for all 30 joints. The joint with the highest PoD is the predicted location.
5. Stack the results into a 31 × 30 map (31 scenarios by 30 joints). A correct result puts the highest value on the diagonal.

## 5. What do you mean by "adaptive"?

Two things, and the slides refer to the second:

- **Adaptive learning rate (the training rule).** The learning rate changes during training. It goes up by 5 % after an epoch where the training error fell, and down by 30 % when it rose. This lets training speed up when it is going well and slow down when it is not.
- **Adaptive network (the name).** The paper calls the model an "adaptive" 1D CNN because it learns its own features from the raw signal, instead of relying on hand-made features.

## 6. Why undersample?

Undersampling means randomly picking as many undamaged frames as there are damaged ones, which gives 1,024 frames per class for training in the paper. It makes the two classes equal, so the network cannot score well by always guessing "undamaged".

The cost is that we throw away most of the undamaged data. Other options are class weights or oversampling the damaged frames. We follow the paper and undersample.

**Check before the talk:** if the test set on B is also balanced, accuracy will look better than it would on the real 1:30 mix. Macro-F1 and ROC-AUC are less affected. This is worth saying if someone asks about accuracy.

## 7. How will you add a centralized system?

The centralized system is **Baseline 2** in the plan. It is a comparison, not a change to the main method.

- **One model, all sensors:** a single 1D CNN takes all 30 channels as input and outputs 31 classes: undamaged, or "joint 1 loose", ..., "joint 30 loose".
- **Same pipeline:** the same 128-sample frames, [-1, 1] scaling and class balancing, trained on A under protocol P2 and tested once on B.
- **Prediction:** the class with the highest score gives the location directly. No PoD is needed, though we can still compare per-joint scores.
- **Same metrics:** localization accuracy, false alarms and inference time, so the result can be set side by side with the 30 per-joint CNNs.
- **The question it answers:** does one model that sees every sensor localize better? Or does the decentralized design do as well while sending less data?
- **Implementation:** the same PyTorch training code. Only the input and output layers change.

## 8. What does "adaptive" mean in the paper, and how is it different from Adam?

**The paper's "adaptive" method:** the paper calls its learning-rate rule "adaptive". It is a fixed rule written by the authors, not a library optimizer. It uses one learning rate for the whole network, and that rate is changed according to the training error.

The paper's rule is a simple loop, and it runs once per backpropagation iteration:

Start the learning rate at 0.001. The paper uses one learning rate for the whole network, not one per weight.
Train one iteration (a backprop pass over the training data), then compare the training MSE with the value from the previous iteration.
Adjust:
If the MSE went down, multiply the learning rate by 1.05 (up 5 %).
Otherwise, multiply it by 0.7 (down 30 %).
Stop when either condition is met:
training classification error reaches 1 %, or
100 iterations have run.

Two details to be precise about in the talk:

The comparison is on MSE, but the stopping test is on classification error.
The paper gives no code for this, so we implement the rule ourselves in PyTorch.

**Adam, which is different:**

- Adam is a standard optimizer from a library. It gives each weight its own step size, based on running averages of its past gradients.
- It still has a base learning rate, which is a hyperparameter. Its common default is also 0.001, so the two numbers are easy to confuse.
- In our project Adam is one option in the Optuna search. The other option is the paper's rule above. Only the paper's rule is "the paper's adaptive method"; Adam is a separate choice that the search compares against it.
