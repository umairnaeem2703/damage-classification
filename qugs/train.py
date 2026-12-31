"""Training loop, the paper's learning-rate rule, early stopping and resume."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import config, evaluate, frames, models


@dataclass
class TrainConfig:
    loss: str = "mse"  # "mse" (Eq. 10 of the paper) or "cross_entropy"
    target_low: float = 0.0  # MSE target of the wrong class; the right class is 1
    optimizer: str = "paper"  # "paper" (gradient descent with the adaptive rate) or "adam"
    lr: float = 0.001
    lr_up: float = 1.05
    lr_down: float = 0.7
    batch_size: int = 24
    max_epochs: int = 100
    stop_error: float | None = 0.01  # stop at this training classification error
    patience: int | None = None  # stop after this many epochs without a better validation F1


class AdaptiveLR:
    """The paper's rule: x1.05 if the training MSE fell in the last epoch, otherwise x0.7."""

    def __init__(self, lr: float = 0.001, up: float = 1.05, down: float = 0.7):
        self.lr, self.up, self.down = lr, up, down
        self.previous: float | None = None

    def step(self, loss: float) -> float:
        if self.previous is not None:
            self.lr *= self.up if loss < self.previous else self.down
        self.previous = loss
        return self.lr


def sample_losses(outputs: torch.Tensor, y: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Loss of each sample. MSE is summed over the outputs, as in Eq. 10, not averaged."""
    if cfg.loss == "mse":
        targets = F.one_hot(y, outputs.shape[1]).to(outputs.dtype)
        targets = targets * (1.0 - cfg.target_low) + cfg.target_low
        return ((outputs - targets) ** 2).sum(dim=1)
    if cfg.loss == "cross_entropy":
        return F.cross_entropy(outputs, y, reduction="none")
    raise ValueError(f"unknown loss {cfg.loss!r}")


@torch.no_grad()
def forward_all(model: nn.Module, x: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i : i + batch_size]) for i in range(0, len(x), batch_size)])


def measure(model: nn.Module, x: torch.Tensor, y: torch.Tensor, cfg: TrainConfig, balanced: bool = False) -> dict:
    """Mean loss, error and macro-F1. `balanced` weights the classes equally in loss and error."""
    outputs = forward_all(model, x)
    losses = sample_losses(outputs, y, cfg)
    predictions = outputs.argmax(dim=1)
    wrong = (predictions != y).float()
    if balanced:
        counts = torch.bincount(y, minlength=outputs.shape[1]).float()
        weights = (1.0 / counts.clamp(min=1))[y]
    else:
        weights = torch.ones_like(losses)
    weights = weights / weights.sum()
    return {
        "loss": float((losses * weights).sum()),
        "error": float((wrong * weights).sum()),
        "f1": evaluate.macro_f1(y.cpu().numpy(), predictions.cpu().numpy(), outputs.shape[1]),
    }


def train_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: TrainConfig,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    seed: int = 0,
    device: torch.device | None = None,
    on_epoch: Callable[[list[dict]], None] | None = None,
) -> list[dict]:
    """Train in place and return one record per epoch.

    Training loss and error are measured on the whole training set after each epoch.
    Validation loss and error weight both classes equally, so they compare directly with
    the training values; `val_f1` is the macro-F1 on the real class mix.
    """
    if cfg.patience and x_val is None:
        raise ValueError("early stopping on validation needs validation frames")
    device = device or config.get_device()
    model.to(device)
    x = torch.as_tensor(x_train, device=device)
    y = torch.as_tensor(y_train, device=device)
    if x_val is not None:
        x_val = torch.as_tensor(x_val, device=device)
        y_val = torch.as_tensor(y_val, device=device)

    if cfg.optimizer == "paper":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)
        rule = AdaptiveLR(cfg.lr, cfg.lr_up, cfg.lr_down)
    elif cfg.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        rule = None
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")

    shuffler = torch.Generator().manual_seed(seed)
    history: list[dict] = []
    best_f1, best_state, waited = -math.inf, None, 0
    for epoch in range(1, cfg.max_epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        order = torch.randperm(len(x), generator=shuffler).to(device)
        for i in range(0, len(x), cfg.batch_size):
            batch = order[i : i + cfg.batch_size]
            if len(batch) == 1 < cfg.batch_size:
                continue  # a leftover single frame: batch normalization cannot use it
            optimizer.zero_grad()
            losses = sample_losses(model(x[batch]), y[batch], cfg)
            # The paper accumulates the sensitivities (a sum); Adam gets the usual mean.
            (losses.sum() if cfg.optimizer == "paper" else losses.mean()).backward()
            optimizer.step()

        train = measure(model, x, y, cfg)
        if not math.isfinite(train["loss"]):
            raise FloatingPointError(f"training diverged at epoch {epoch}: loss is {train['loss']}")
        record = {"epoch": epoch, "lr": lr, "train_loss": train["loss"], "train_error": train["error"]}
        if x_val is not None:
            val = measure(model, x_val, y_val, cfg, balanced=True)
            record.update(val_loss=val["loss"], val_error=val["error"], val_f1=val["f1"])
        record["seconds"] = time.perf_counter() - start
        history.append(record)
        if on_epoch:
            on_epoch(history)

        if rule:
            optimizer.param_groups[0]["lr"] = rule.step(train["loss"])
        if cfg.patience:
            if record["val_f1"] > best_f1:
                best_f1, waited = record["val_f1"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
                if waited >= cfg.patience:
                    break
        if cfg.stop_error is not None and train["error"] <= cfg.stop_error:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return history


def load_experiment(name: str) -> dict:
    """A configuration from configs/<name>.json."""
    experiment = json.loads((config.CONFIGS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    if config.SMOKE_TEST:  # synthetic data: only check that the notebook runs
        experiment["train"]["max_epochs"] = min(experiment["train"]["max_epochs"], 5)
    return experiment


def build_model(experiment: dict, **overrides) -> models.JointCNN:
    """An initialized network for a configuration; `overrides` picks e.g. the central model's shape."""
    kwargs = dict(experiment["model"])
    init_range = kwargs.pop("init_range", None)
    for key in ("conv_channels", "dense"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    kwargs["output_activation"] = experiment["train"]["loss"] == "mse"
    kwargs.update(overrides)
    kwargs.setdefault("frame_len", experiment["frame_len"])
    network = models.CentralCNN if kwargs.get("in_channels", 1) > 1 else models.JointCNN
    return models.init_weights(network(**kwargs), init_range)


def run_dir(run_name: str, joint: int | None, seed: int, runs_dir: Path | None = None) -> Path:
    """runs/<run_name>/seed<seed>/joint<j>, or .../central for the centralized network (joint None)."""
    folder = "central" if joint is None else f"joint{joint:02d}"
    return Path(runs_dir or config.RUNS_DIR) / run_name / f"seed{seed}" / folder


def _fit_or_reload(
    out: Path, settings: dict, model: nn.Module, cfg: TrainConfig, data: frames.JointData, seed: int,
    device: torch.device | None, on_epoch: Callable[[list[dict]], None] | None, watch: bool,
) -> pd.DataFrame:
    """Train `model` and save it in `out`, or load it if `out` holds a finished run with the same settings."""
    settings = json.loads(json.dumps(settings))  # the form it will have when read back
    if (out / "done.json").is_file():
        saved = json.loads((out / "settings.json").read_text())
        if saved != settings:
            raise ValueError(f"{out} holds a run with other settings; choose a new run_name")
        model.load_state_dict(torch.load(out / "model.pt", map_location="cpu", weights_only=True))
        model.to(device or config.get_device()).eval()
        return pd.read_csv(out / "history.csv")

    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))

    def record(history: list[dict]) -> None:
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if on_epoch:
            on_epoch(history)

    held_out = (data.x_eval.reshape(-1, *data.x_eval.shape[2:]), data.y_eval.reshape(-1)) if watch else (None, None)
    history = train_model(model, data.x_train, data.y_train, cfg, *held_out, seed, device, record)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    (out / "done.json").write_text(json.dumps({"epochs": len(history)}))
    return pd.DataFrame(history)


def train_joint(
    signals: np.ndarray,
    joint: int,
    experiment: dict,
    protocol: str,
    seed: int = 0,
    run_name: str | None = None,
    device: torch.device | None = None,
    on_epoch: Callable[[list[dict]], None] | None = None,
    runs_dir: Path | None = None,
    watch: bool = True,
    per_class: int | None = None,
) -> tuple[nn.Module, pd.DataFrame, frames.JointData]:
    """Train (or reload) one joint's network. A finished joint is skipped after a disconnect.

    Saves model.pt, history.csv (every epoch) and settings.json under
    runs/<run_name>/seed<seed>/joint<j>/. Returns the model, the history and the data.
    `watch=False` skips the held-out measurement after each epoch, which takes about half
    of the time. It only ever observes, so the trained model is the same either way.
    `per_class` (P2 only) trains on that many frames of each class; give such a run its own `run_name`.
    """
    cfg = TrainConfig(**experiment["train"])
    if protocol == "p1" and cfg.patience:
        raise ValueError("P1's held-out frames are its test set, so they cannot drive early stopping")
    if cfg.patience and not watch:
        raise ValueError("early stopping on validation needs watch=True")
    data = frames.joint_data(signals, joint, experiment["frame_len"], protocol, seed, per_class)
    out = run_dir(run_name or f"{experiment['name']}_{protocol}", joint, seed, runs_dir)
    settings = {
        "joint": joint,
        "protocol": protocol,
        "seed": seed,
        "frame_len": experiment["frame_len"],
        "model": experiment["model"],
        "train": asdict(cfg),
        "n_samples": int(signals.shape[-1]),
    }
    if per_class is not None:  # left out otherwise, so that earlier runs can still be reloaded
        settings["per_class"] = per_class
    config.set_seed(seed * 1000 + joint)
    model = build_model(experiment)
    return model, _fit_or_reload(out, settings, model, cfg, data, seed, device, on_epoch, watch), data


def train_central(
    data: frames.JointData,
    experiment: dict,
    seed: int = 0,
    run_name: str | None = None,
    device: torch.device | None = None,
    on_epoch: Callable[[list[dict]], None] | None = None,
    runs_dir: Path | None = None,
    watch: bool = True,
) -> tuple[nn.Module, pd.DataFrame]:
    """Train (or reload) the centralized network on the frames of `frames.central_data` (protocol P2).

    Saves the same files as `train_joint`, under runs/<run_name>/seed<seed>/central/.
    """
    cfg = TrainConfig(**experiment["train"])
    if cfg.patience and not watch:
        raise ValueError("early stopping on validation needs watch=True")
    out = run_dir(run_name or f"{experiment['name']}_p2", None, seed, runs_dir)
    settings = {
        "protocol": "p2",
        "seed": seed,
        "frame_len": experiment["frame_len"],
        "model": experiment["model"],
        "train": asdict(cfg),
        "training_frames": len(data.x_train),
    }
    config.set_seed(seed * 1000)
    model = build_model(experiment)
    return model, _fit_or_reload(out, settings, model, cfg, data, seed, device, on_epoch, watch)


def train_joints(
    signals: np.ndarray,
    joints: Iterable[int],
    experiment: dict,
    protocol: str,
    seed: int = 0,
    run_name: str | None = None,
    device: torch.device | None = None,
    runs_dir: Path | None = None,
    watch: bool = True,
    monitor: Callable[[int], Callable[[list[dict]], None]] | None = None,
    per_class: int | None = None,
) -> dict[int, dict]:
    """Train (or reload) several joints one after the other and evaluate each on its held-out frames.

    `monitor(joint)` returns the `on_epoch` callback of that joint. Each entry of the result holds
    the model, the history and the output of `evaluate.evaluate_joint`; the frames are not kept.
    """
    results = {}
    for joint in joints:
        start = time.perf_counter()
        model, history, data = train_joint(
            signals, joint, experiment, protocol, seed, run_name, device,
            monitor(joint) if monitor else None, runs_dir, watch, per_class,
        )
        result = evaluate.evaluate_joint(model, data.x_eval, data.y_eval)
        results[joint] = {"model": model, "history": history, "result": result}
        print(
            f"joint {joint:>2}: {len(history):>3} epochs, training error {history['train_error'].iloc[-1]:.2%}, "
            f"held-out error {1 - result['balanced']['accuracy']:.2%} (balanced), "
            f"{time.perf_counter() - start:.0f} s"
        )
    return results


def joint_table(results: dict[int, dict], stop_error: float | None = 0.01) -> pd.DataFrame:
    """One row per joint: how training ended, then held-out metrics on the real and the balanced mix."""
    rows = {}
    for joint, entry in results.items():
        last = entry["history"].iloc[-1]
        rows[joint] = {
            "epochs": int(last["epoch"]),
            "reached target": stop_error is not None and last["train_error"] <= stop_error,
            "train_error": last["train_error"],
            **evaluate.metric_row(entry["result"]),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("joint")
