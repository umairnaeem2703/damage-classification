"""Report-ready figures. Each function returns a matplotlib figure; save_figure writes it."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import welch

from . import config, frames

# Validated colour-blind-safe pair and a one-hue ramp for magnitudes.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "qugs_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
STYLE = {
    "figure.facecolor": "white",
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "text.color": INK,
    "axes.titlesize": 10,
    "axes.labelcolor": INK_SOFT,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
}


def set_style() -> None:
    plt.rcParams.update(STYLE)


def save_figure(fig: plt.Figure, name: str, directory: Path | None = None) -> Path:
    path = Path(directory or config.RESULTS_DIR / "figures") / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return path


def raw_frames(signals: np.ndarray, joint: int, frame: int = 0, frame_len: int = 128) -> plt.Figure:
    """One frame of sensor `joint`, undamaged and damaged: in m/s^2 and after scaling."""
    ms = np.arange(frame_len) / config.SAMPLING_RATE * 1000
    window = slice(frame * frame_len, (frame + 1) * frame_len)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4), sharex=True, sharey="col", layout="constrained")
    rows = [(0, "undamaged", BLUE), (joint, f"damaged at joint {joint}", ORANGE)]
    for (scenario, label, color), row in zip(rows, axes):
        raw = np.asarray(signals[scenario, joint - 1, window])
        for axis, values in zip(row, (raw, frames.scale_frames(raw))):
            axis.plot(ms, values, color=color)
        row[0].set_ylabel(f"{label}\n(m/s²)")
        row[1].set_ylabel("scaled")
    axes[0, 0].set_title("Raw acceleration")
    axes[0, 1].set_title("Scaled to [-1, 1]")
    for axis in axes[1]:
        axis.set_xlabel("time (ms)")
    fig.suptitle(f"Sensor {joint}, frame {frame}")
    return fig


def spectra(signals: np.ndarray, joints: list[int]) -> plt.Figure:
    """Welch power spectra of each joint's own sensor, undamaged against damaged."""
    fig, axes = plt.subplots(
        len(joints), 1, figsize=(7.2, 2.2 * len(joints)), sharex=True, squeeze=False, layout="constrained"
    )
    for axis, joint in zip(axes[:, 0], joints):
        for scenario, label, color in ((0, "undamaged", BLUE), (joint, "damaged at this joint", ORANGE)):
            f, power = welch(np.asarray(signals[scenario, joint - 1]), fs=config.SAMPLING_RATE, nperseg=1024)
            axis.semilogy(f, power, color=color, label=label, linewidth=1.2)
        axis.set_title(f"Joint {joint}")
        axis.set_ylabel("PSD ((m/s²)²/Hz)")
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("frequency (Hz)")
    return fig


def scenario_heatmap(
    values: np.ndarray, title: str, label: str, joints: list[int] | None = None, vmax: float | None = None
) -> plt.Figure:
    """A (31 recordings x sensors or joint models) map, e.g. channel RMS or the PoD map."""
    joints = list(joints or range(1, values.shape[1] + 1))
    width = max(3.0, 0.2 * len(joints) + 2.0)
    fig, axis = plt.subplots(figsize=(width, 6.0), layout="constrained")
    image = axis.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=vmax, aspect="auto")
    axis.grid(False)
    axis.set_xticks(range(len(joints)), joints, fontsize=7)
    axis.set_yticks(range(len(values)), ["U", *(f"D{j}" for j in range(1, len(values)))], fontsize=7)
    axis.set_xlabel("joint")
    axis.set_ylabel("recording")
    axis.set_title(title)
    fig.colorbar(image, ax=axis, label=label, shrink=0.8)
    return fig


def confusion(matrix: np.ndarray, labels: list[str], title: str) -> plt.Figure:
    """Row-normalized confusion matrix; the counts are written in for small matrices."""
    matrix = np.asarray(matrix, dtype=float)
    share = matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1e-12, None)
    size = max(3.2, 0.2 * len(labels) + 1.5)
    fig, axis = plt.subplots(figsize=(size, size), layout="constrained")
    image = axis.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    axis.grid(False)
    many = len(labels) > 5
    axis.set_xticks(range(len(labels)), labels, fontsize=7 if many else 9, rotation=90 if many else 0)
    axis.set_yticks(range(len(labels)), labels, fontsize=7 if len(labels) > 5 else 9)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    if len(labels) <= 5:
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, f"{value:,.0f}\n{share[i, j]:.1%}", ha="center", va="center",
                      color="white" if share[i, j] > 0.5 else INK)
    fig.colorbar(image, ax=axis, label="share of the true class", shrink=0.8)
    return fig


def training_curves(history, title: str = "") -> plt.Figure:
    """Loss, error and learning rate per epoch, each on its own axis."""
    records = history.to_dict("records") if hasattr(history, "to_dict") else list(history)
    epochs = [r["epoch"] for r in records]
    marker = "o" if len(records) < 3 else None
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.8), layout="constrained")
    for axis, key, name in zip(axes[:2], ("loss", "error"), ("Loss per frame", "Classification error")):
        axis.plot(epochs, [r[f"train_{key}"] for r in records], color=BLUE, label="training", marker=marker)
        if records and f"val_{key}" in records[0]:
            axis.plot(epochs, [r[f"val_{key}"] for r in records], color=ORANGE,
                      label="validation (balanced)", marker=marker)
            axis.legend()
        axis.set_title(name)
        axis.set_ylim(bottom=0)
    axes[2].plot(epochs, [r["lr"] for r in records], color=BLUE, marker=marker)
    axes[2].set_title("Learning rate")
    for axis in axes:
        axis.set_xlabel("epoch")
    if title:
        fig.suptitle(title)
    return fig


def p2_split(signals: np.ndarray, joint: int, boundary: int) -> plt.Figure:
    """Vibration level of one sensor over each recording, with the P2 validation part shaded."""
    second = config.SAMPLING_RATE
    fig, axis = plt.subplots(figsize=(7.2, 2.6), layout="constrained")
    for scenario, label, color in ((0, "undamaged", BLUE), (joint, f"damaged at joint {joint}", ORANGE)):
        level = np.sqrt((frames.cut_frames(np.asarray(signals[scenario, joint - 1]), second) ** 2).mean(axis=1))
        axis.plot(np.arange(len(level)) + 0.5, level, color=color, label=label)
    end = signals.shape[-1] / second
    axis.axvspan(boundary / second, end, color=GRID, zorder=0, linewidth=0)
    axis.set_xlim(0, end)
    axis.set_ylim(bottom=0)
    top = axis.get_xaxis_transform()  # x in seconds, y as a share of the axis height
    axis.text(boundary / second / 2, 0.06, "training", transform=top, ha="center", color=INK_SOFT)
    axis.text((boundary / second + end) / 2, 0.06, "validation", transform=top, ha="center", color=INK_SOFT)
    axis.set_xlabel("time in the recording (s)")
    axis.set_ylabel("RMS per second (m/s²)")
    fig.suptitle(f"Sensor {joint}: every recording is split at the same time", fontsize=10)
    fig.legend(loc="outside lower center", ncols=2)
    return fig


def error_grid(histories: dict[int, object], stop_error: float | None = 0.01) -> plt.Figure:
    """Training error per epoch, one small panel per joint on shared axes.

    If the histories hold a validation error (balanced), it is drawn too.
    """
    columns = min(6, len(histories))
    rows = -(-len(histories) // columns)
    watched = all("val_error" in history for history in histories.values())
    fig, axes = plt.subplots(
        rows, columns, figsize=(1.7 * columns + 0.6, 1.35 * rows + 0.6), sharex=True, sharey=True,
        squeeze=False, layout="constrained",
    )
    for axis in axes.ravel()[len(histories):]:
        axis.set_visible(False)
    highest = 0.0
    for axis, (joint, history) in zip(axes.ravel(), histories.items()):
        axis.plot(history["epoch"], history["train_error"] * 100, color=BLUE, label="training")
        highest = max(highest, history["train_error"].max())
        if watched:
            axis.plot(history["epoch"], history["val_error"] * 100, color=ORANGE, label="validation (balanced)")
            highest = max(highest, history["val_error"].max())
        if stop_error is not None:
            axis.axhline(stop_error * 100, color=INK_SOFT, linewidth=0.8, linestyle="--")
        axis.set_title(f"Joint {joint}", fontsize=8)
    # The axes are shared, so the limit is set once, after every joint is drawn.
    axes[0, 0].set_ylim(0, 105 * highest or 1)
    fig.supxlabel("epoch", fontsize=9)
    fig.supylabel("classification error (%)" if watched else "training error (%)", fontsize=9)
    title = "Training and validation error per joint" if watched else "Training error per joint"
    if stop_error is not None:
        title += f" (dashed: the {stop_error:.0%} stopping target)"
    fig.suptitle(title, fontsize=10)
    if watched:
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower right", ncols=2)
    return fig


def paired_errors(first, second, labels: tuple[str, str], ylabel: str = "classification error (%)") -> plt.Figure:
    """Two error rates (0 to 1) per joint, joined by a line. Both are series indexed by joint."""
    fig, axis = plt.subplots(figsize=(7.2, 3), layout="constrained")
    first, second = first * 100, second * 100
    x = np.arange(len(first))
    axis.vlines(x, first, second, color=AXIS, linewidth=1, zorder=1)
    for values, label, color, marker, order in ((first, labels[0], BLUE, "o", 2), (second, labels[1], ORANGE, "D", 3)):
        axis.scatter(x, values, s=36, color=color, marker=marker, edgecolor="white", linewidth=0.8, label=label,
                     zorder=order, clip_on=False)
    axis.set_xticks(x, first.index, fontsize=7)
    axis.grid(axis="x", visible=False)
    axis.set_ylim(bottom=0)
    axis.set_xlabel("joint")
    axis.set_ylabel(ylabel)
    fig.legend(loc="outside upper right", ncols=2)
    return fig


def joint_errors(table) -> plt.Figure:
    """Training against held-out error of every joint, both on the 1:1 class mix."""
    return paired_errors(table["train_error"], 1 - table["balanced_accuracy"], ("training", "held-out (balanced)"))
