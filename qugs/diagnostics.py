"""Training diagnostics, following the Week 6 lecture (slides 30-39).

Each check prints PASS or FAIL and is recorded. The next notebook cell calls
`require`, which refuses to go on until the named checks have passed.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from . import config, frames, plots
from .train import TrainConfig, forward_all, measure, train_model


class Checks:
    def __init__(self):
        self.results: dict[str, bool] = {}

    def record(self, name: str, passed: bool, detail: str = "") -> bool:
        self.results[name] = bool(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}{': ' + detail if detail else ''}")
        return bool(passed)

    def approve(self, name: str, decision: bool) -> bool:
        """Your own decision, after reading the curves. The synthetic smoke test approves itself."""
        if config.SMOKE_TEST:
            return self.record(name, True, "approved automatically (synthetic smoke test)")
        return self.record(name, decision, "approved" if decision else "waiting for your decision")

    def require(self, *names: str) -> None:
        pending = [n for n in names if not self.results.get(n)]
        if pending:
            raise RuntimeError(f"These checks have not passed yet: {', '.join(pending)}")


def check_inputs(checks: Checks, x: np.ndarray, y: np.ndarray, name: str = "inputs") -> bool:
    """Frames in [-1, 1], no missing values, classes 1:1."""
    finite = bool(np.isfinite(x).all())
    low, high = float(np.min(x)), float(np.max(x))
    counts = np.bincount(y)
    passed = finite and low >= -1.0 and high <= 1.0 and len(counts) > 1 and counts.min() == counts.max()
    return checks.record(name, passed, f"range [{low:.2f}, {high:.2f}], finite={finite}, per class {counts.tolist()}")


def check_time_split(
    checks: Checks, split: frames.Split, frame_len: int, n_samples: int, name: str = "split in time"
) -> bool:
    """P2: every training frame ends before the boundary, and every validation frame starts after it."""
    rate = config.SAMPLING_RATE
    boundary = frames.p2_boundary(n_samples)
    training_end = (int(split.train_index[:, 1].max()) + 1) * frame_len
    validation_start = int(split.eval_index.min()) * frame_len
    return checks.record(
        name, training_end <= boundary <= validation_start,
        f"training uses 0 to {training_end / rate:.1f} s, validation {validation_start / rate:.1f} "
        f"to {n_samples / rate:.1f} s of every recording",
    )


def expected_initial_loss(cfg: TrainConfig, n_outputs: int = 2) -> float:
    """Loss per frame of a network that does not prefer any class yet."""
    if cfg.loss == "cross_entropy":
        return math.log(n_outputs)
    return 1.0 + (n_outputs - 1) * cfg.target_low**2  # outputs near 0


def check_initial_loss(
    checks: Checks, model: nn.Module, x: np.ndarray, y: np.ndarray, cfg: TrainConfig,
    tolerance: float = 0.5, name: str = "initial loss",
) -> bool:
    """The first loss is finite and near the chance value."""
    model = model.to("cpu")
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    loss = measure(model, x, y, cfg)["loss"]
    with torch.no_grad():
        n_outputs = model(x[:2]).shape[1]
    expected = expected_initial_loss(cfg, n_outputs)
    passed = math.isfinite(loss) and abs(loss - expected) <= tolerance * expected
    return checks.record(name, passed, f"{loss:.3f}, expected about {expected:.3f}")


def check_overfit(
    checks: Checks, build: Callable[[], nn.Module], x: np.ndarray, y: np.ndarray, cfg: TrainConfig,
    n_frames: int = 64, max_epochs: int = 500, target: float = 0.98, seed: int = 0, name: str = "overfit 64 frames",
) -> list[dict]:
    """A fresh network must be able to memorise a few frames (half of each class)."""
    classes = np.unique(y)
    chosen = np.concatenate([np.flatnonzero(y == c)[: n_frames // len(classes)] for c in classes])
    small = TrainConfig(**{**cfg.__dict__, "max_epochs": max_epochs, "stop_error": 0.0, "patience": None})
    config.set_seed(seed)
    history = train_model(build(), x[chosen], y[chosen], small, seed=seed, device=torch.device("cpu"))
    accuracy = 1.0 - history[-1]["train_error"]
    checks.record(name, accuracy >= target, f"accuracy {accuracy:.1%} after {len(history)} epochs")
    return history


def layer_activations(model: nn.Module, x: np.ndarray) -> dict[str, np.ndarray]:
    """Outputs of every hidden activation layer for some frames, as (frames, units, ...).

    The output layer is left out: a trained tanh output is meant to sit near 0 or 1.
    """
    captured: dict[str, np.ndarray] = {}
    hooks = []
    kinds = (nn.Tanh, nn.ReLU, nn.Sigmoid)
    classifier = getattr(model, "classifier", None)
    output_layer = classifier[-1] if classifier is not None else None
    layers = [m for m in model.modules() if isinstance(m, kinds) and m is not output_layer]
    for i, layer in enumerate(layers, 1):
        label = f"activation {i}"

        def keep(_module, _inputs, output, label=label):
            captured[label] = output.detach().cpu().numpy()

        hooks.append(layer.register_forward_hook(keep))
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        model(torch.as_tensor(np.asarray(x), device=device))
    for hook in hooks:
        hook.remove()
    return captured


def inactive_share(outputs: np.ndarray, activation: str) -> float:
    """ReLU: share of units that are zero for every frame. Tanh/sigmoid: share of saturated outputs."""
    if activation == "relu":
        axes = tuple(i for i in range(outputs.ndim) if i != 1)
        return float((outputs.max(axis=axes) <= 0).mean())
    if activation == "tanh":
        return float((np.abs(outputs) > 0.99).mean())
    return float(((outputs < 0.01) | (outputs > 0.99)).mean())


def check_activations(
    checks: Checks, model: nn.Module, x: np.ndarray, limit: float = 0.5, name: str = "active units"
) -> bool:
    """No layer may have more than `limit` dead (ReLU) or saturated (tanh) units."""
    activation = model.activation_name
    shares = {k: inactive_share(v, activation) for k, v in layer_activations(model, x).items()}
    kind = "dead" if activation == "relu" else "saturated"
    detail = ", ".join(f"{k} {v:.0%} {kind}" for k, v in shares.items())
    return checks.record(name, max(shares.values()) <= limit, detail)


def plot_activations(model: nn.Module, x: np.ndarray, title: str = "Activations") -> plt.Figure:
    """A histogram of each layer's activations."""
    captured = layer_activations(model, x)
    fig, axes = plt.subplots(
        1, len(captured), figsize=(2.2 * len(captured), 2.4), squeeze=False, layout="constrained"
    )
    for axis, (label, values) in zip(axes[0], captured.items()):
        axis.hist(values.ravel(), bins=40, color=plots.BLUE)
        axis.set_title(label)
        axis.set_yticks([])
    fig.suptitle(title)
    return fig


def time_epoch(
    model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, cfg: TrainConfig,
    x_eval: np.ndarray | None = None, epochs: int = 3, device: torch.device | None = None,
) -> tuple[float, float]:
    """Seconds for one training epoch, and for one pass over the held-out frames (0 without them).

    The first epoch is slower while PyTorch warms up, so it is left out. `model` gets trained
    a little: pass one you will throw away.
    """
    device = device or config.get_device()
    short = TrainConfig(**{**cfg.__dict__, "max_epochs": epochs, "stop_error": None, "patience": None})
    history = train_model(model, x_train, y_train, short, device=device)
    training = float(np.median([r["seconds"] for r in history[1:] or history]))
    if x_eval is None:
        return training, 0.0
    held_out = torch.as_tensor(x_eval.reshape(-1, *x_eval.shape[2:]), device=device)
    start = time.perf_counter()
    forward_all(model, held_out).cpu()  # .cpu() waits for the GPU
    return training, time.perf_counter() - start


def estimate_runtime(
    seconds_per_epoch: float, max_epochs: int = 100, joints: tuple[int, ...] = (1, 3, 30), seeds: int = 1
) -> dict[int, float]:
    """Worst-case minutes (every joint uses all epochs) before scaling up."""
    minutes = {n: seconds_per_epoch * max_epochs * n * seeds / 60 for n in joints}
    for n, value in minutes.items():
        print(f"{n:>2} joint(s), {seeds} seed(s): at most {value:.1f} min")
    return minutes


def check_same_curves(
    checks: Checks, history, other, epochs: int = 10, tolerance: float = 0.005, name: str = "same curves on both machines"
) -> bool:
    """The same seed trained on two machines gives nearly the same training loss.

    Rounding alone changes the loss by far less than the tolerance, while another seed or split changes
    it by 1 % or more from the first epoch.
    """
    n = min(epochs, len(history), len(other))
    here, there = history["train_loss"].to_numpy()[:n], other["train_loss"].to_numpy()[:n]
    difference = float(np.max(np.abs(here - there) / there))
    return checks.record(name, difference <= tolerance, f"training loss differs by at most {difference:.2%} in {n} epochs")


class LiveCurves:
    """Pass as `on_epoch` to redraw the training curves in place after each epoch."""

    def __init__(self, title: str = "", every: int = 1):
        self.title, self.every, self.handle = title, every, None

    def __call__(self, history: list[dict]) -> None:
        from IPython.display import display

        last = history[-1]
        if last["epoch"] % self.every and last["epoch"] != 1:
            return
        heading = (
            f"{self.title} epoch {last['epoch']}: loss {last['train_loss']:.4f}, "
            f"error {last['train_error']:.2%}, rate {last['lr']:.2g}"
        )
        fig = plots.training_curves(history, heading)
        if self.handle is None:
            self.handle = display(fig, display_id=True)
        else:
            self.handle.update(fig)
        plt.close(fig)


def diagnose_curves(history) -> str:
    """A hint about under- or overfitting. It is only a hint: you make the call."""
    records = history.to_dict("records") if hasattr(history, "to_dict") else list(history)
    if len(records) < 3:
        return "Too few epochs to judge."
    losses = [r["train_loss"] for r in records]
    last = records[-1]
    if last["train_error"] > 0.10:
        window = max(1, len(losses) // 10)
        earlier, recent = np.mean(losses[-2 * window : -window]), np.mean(losses[-window:])
        if recent < 0.98 * earlier:
            return "Possible underfitting: training was still improving when it stopped."
        return "Possible underfitting: the training error stays high and the loss is flat."
    if "val_loss" in last:
        best = min(range(len(records)), key=lambda i: records[i]["val_loss"])
        rose = last["val_loss"] > 1.1 * records[best]["val_loss"]
        if rose and last["train_loss"] < records[best]["train_loss"]:
            return (
                f"Possible overfitting: validation loss rose after epoch {records[best]['epoch']} "
                "while training loss kept falling."
            )
        if last["val_error"] - last["train_error"] > 0.10:
            return "Possible overfitting: a large gap between training and validation error."
        return "Looks like a good fit: low training error and a small gap to validation."
    return "Training error is low. There is no validation curve to judge generalization."
