"""Frame metrics, the PoD map, localization, false alarms and timing.

A PoD map has one row per recording (scenario) and one column per joint model:
the share of that recording's frames the model labels "damaged".
scikit-learn is used only for metrics.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from . import config


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(f1_score(y_true, y_pred, labels=range(n_classes), average="macro", zero_division=0))


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray, balanced: bool = False) -> dict:
    """Frame-level metrics with "damaged" as the positive class.

    `balanced=True` weights the two classes equally (the 1:1 mix) using every frame,
    so it adds no sampling noise.
    """
    y_true, y_pred, score = np.ravel(y_true), np.ravel(y_pred), np.ravel(score)
    weight = compute_sample_weight("balanced", y_true) if balanced else None
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1], sample_weight=weight).ravel()

    def ratio(a, b):
        return float(a / b) if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": (f1 + ratio(2 * tn, 2 * tn + fp + fn)) / 2,
        "roc_auc": float(roc_auc_score(y_true, score, sample_weight=weight)),
        "fpr": ratio(fp, fp + tn),
        "fnr": ratio(fn, fn + tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


@torch.no_grad()
def predict(model: torch.nn.Module, x: np.ndarray, batch_size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Predicted class of each frame, and the raw outputs."""
    model.eval()
    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(x))
    outputs = torch.cat([model(x[i : i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)])
    return outputs.argmax(dim=1).numpy(), outputs.numpy()


def evaluate_joint(model: torch.nn.Module, x_eval: np.ndarray, y_eval: np.ndarray) -> dict:
    """Evaluate one joint model on a (scenarios, frames, frame_len) grid.

    Returns the predictions and damage scores on the same grid, and the metrics
    on the real class mix and on the balanced mix.
    """
    grid = x_eval.shape[:2]
    pred, outputs = predict(model, x_eval.reshape(-1, x_eval.shape[-1]))
    score = outputs[:, 1] - outputs[:, 0]
    return {
        "pred": pred.reshape(grid),
        "score": score.reshape(grid),
        "real": binary_metrics(y_eval, pred, score),
        "balanced": binary_metrics(y_eval, pred, score, balanced=True),
    }


def evaluate_central(model: torch.nn.Module, x_eval: np.ndarray) -> dict:
    """Evaluate the centralized model on a (31, frames, sensors, frame_len) grid.

    Besides the 31-class accuracy, each joint gets the same yes/no metrics as its own network would:
    "damaged" means that the model chose this joint's class. The score is the margin over the best other class.
    """
    grid = x_eval.shape[:2]
    pred, outputs = predict(model, x_eval.reshape(-1, *x_eval.shape[2:]))
    y = np.repeat(np.arange(grid[0]), grid[1])
    joints = {}
    for joint in range(1, outputs.shape[1]):
        score = outputs[:, joint] - np.delete(outputs, joint, axis=1).max(axis=1)
        truth, chosen = (y == joint).astype(int), (pred == joint).astype(int)
        joints[joint] = {
            "pred": chosen.reshape(grid),
            "score": score.reshape(grid),
            "real": binary_metrics(truth, chosen, score),
            "balanced": binary_metrics(truth, chosen, score, balanced=True),
        }
    return {
        "pred": pred.reshape(grid),
        "accuracy": float((pred == y).mean()),
        "macro_f1": macro_f1(y, pred, outputs.shape[1]),
        "confusion": confusion_matrix(y, pred, labels=range(outputs.shape[1])),
        "joints": joints,
    }


def metric_row(result: dict) -> dict:
    """The metrics of one joint on the real and the balanced mix, without the counts."""
    return {
        f"{mix}_{name}": value
        for mix in ("real", "balanced")
        for name, value in result[mix].items()
        if name not in ("tn", "fp", "fn", "tp")
    }


def metric_table(results: dict[int, dict]) -> pd.DataFrame:
    """One row per joint from the outputs of `evaluate_joint`, or from "joints" of `evaluate_central`."""
    rows = {joint: metric_row(result) for joint, result in results.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("joint")


def metric_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over the joints of every metric, on both class mixes."""
    metrics = ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "fpr", "fnr"]
    return pd.DataFrame(
        {
            f"{mix} mix, {statistic}": [getattr(table[f"{mix}_{m}"], statistic)() for m in metrics]
            for mix in ("real", "balanced")
            for statistic in ("mean", "std")
        },
        index=pd.Index(metrics, name="metric"),
    )


def pod_table(pod: np.ndarray) -> pd.DataFrame:
    """The PoD map with its recording and joint names, for saving."""
    recordings = ["U", *(f"D{joint}" for joint in range(1, len(pod)))]
    return pd.DataFrame(pod, index=pd.Index(recordings, name="recording"), columns=range(1, pod.shape[1] + 1))


def summarize(table: pd.DataFrame, pod: np.ndarray, watch: tuple[int, ...] = ()) -> dict:
    """One column of a comparison: means over the 30 joints, then localization and false alarms.

    `watch` lists joints whose PoD on the undamaged frame is shown as well.
    """
    localized, alarms = localization(pod), false_alarms(pod)
    return {
        "held-out error, balanced mix": 1 - table["balanced_accuracy"].mean(),
        "held-out error, real mix": 1 - table["real_accuracy"].mean(),
        **{f"{m}, real mix": table[f"real_{m}"].mean() for m in ("precision", "recall", "macro_f1", "roc_auc")},
        "localized recordings (of 30)": sum(localized["correct"].values()),
        "false alarms (of 900)": alarms["count"],
        "false alarms on the undamaged frame": alarms["on undamaged structure"],
        **{f"PoD of joint {joint} on the undamaged frame": pod[0, joint - 1] for joint in watch},
    }


def pod_map(predictions: list[np.ndarray]) -> np.ndarray:
    """PoD[scenario, model] from each model's (scenarios, frames) predictions."""
    return np.stack([p.mean(axis=1) for p in predictions], axis=1)


def localization(pod: np.ndarray, joints: list[int] | None = None) -> dict:
    """Share of damaged recordings whose damaged joint has the highest PoD.

    `joints` lists the joint of each column (default 1-30). A tie counts as a miss.
    """
    joints = list(joints or range(1, pod.shape[1] + 1))
    correct = {}
    for column, joint in enumerate(joints):
        row = pod[joint]
        others = np.delete(row, column)
        correct[joint] = bool(others.size == 0 or row[column] > others.max())
    return {"accuracy": float(np.mean(list(correct.values()))), "correct": correct}


def false_alarms(pod: np.ndarray, joints: list[int] | None = None, threshold: float = 0.5) -> dict:
    """Undamaged joints whose PoD exceeds the threshold, over all recordings."""
    joints = list(joints or range(1, pod.shape[1] + 1))
    undamaged = np.ones(pod.shape, dtype=bool)
    for column, joint in enumerate(joints):
        undamaged[joint, column] = False
    alarms = (pod > threshold) & undamaged
    return {
        "count": int(alarms.sum()),
        "rate": float(alarms.sum() / undamaged.sum()),
        "on undamaged structure": int(alarms[0].sum()),
    }


def central_pod(pred: np.ndarray, n_joints: int = config.N_JOINTS) -> np.ndarray:
    """PoD-style map for the centralized model: share of frames assigned to each joint's class."""
    return np.stack([(pred == joint).mean(axis=1) for joint in range(1, n_joints + 1)], axis=1)


def inference_time(model: torch.nn.Module, frame_len: int, in_channels: int = 1, repeats: int = 50) -> float:
    """Median milliseconds to classify 1 s of signal (the paper reports 22 ms)."""
    device = next(model.parameters()).device
    n = config.SAMPLING_RATE // frame_len
    shape = (n, frame_len) if in_channels == 1 else (n, in_channels, frame_len)
    x = torch.zeros(shape, device=device)
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(repeats):
            start = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def mean_sd(values) -> str:
    """'mean ± SD' over seeds, with the sample standard deviation."""
    values = np.asarray(values, dtype=float)
    sd = values.std(ddof=1) if values.size > 1 else 0.0
    return f"{values.mean():.4f} ± {sd:.4f}"
