"""Framing, the P1 and P2 splits, class balancing and [-1, 1] scaling.

Split terms: a *scenario* is one recording (0 undamaged, j damaged at joint j).
Joint j's network sees only sensor j, so "damaged" frames come from scenario j
and "undamaged" frames from the other 30.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config

FRAME_LENGTHS = (128, 256, 512)
P2_TRAIN_SHARE = 0.8


def scale_frames(frames: np.ndarray) -> np.ndarray:
    """Scale each frame (last axis) to [-1, 1], as in the authors' normalize.m.

    normalize.m divides by zero on a constant frame; such frames become zeros here.
    """
    frames = np.asarray(frames, dtype=np.float32)
    low = frames.min(axis=-1, keepdims=True)
    span = frames.max(axis=-1, keepdims=True) - low
    scaled = 2.0 * (frames - low) / np.where(span == 0, 1.0, span) - 1.0
    return np.where(span == 0, 0.0, scaled).astype(np.float32)


def cut_frames(signal: np.ndarray, frame_len: int) -> np.ndarray:
    """(..., samples) -> (..., frames, frame_len), non-overlapping; the remainder is dropped."""
    n = signal.shape[-1] // frame_len
    return signal[..., : n * frame_len].reshape(*signal.shape[:-1], n, frame_len)


def joint_frames(signals: np.ndarray, joint: int, frame_len: int) -> np.ndarray:
    """Scaled frames of sensor `joint` (1-30) in every recording: (31, frames, frame_len)."""
    channel = np.asarray(signals[:, joint - 1, :], dtype=np.float32)
    return scale_frames(cut_frames(channel, frame_len))


def p2_boundary(n_samples: int) -> int:
    """First validation sample: about 80 %, a multiple of 512 so all frame lengths share it."""
    return int(P2_TRAIN_SHARE * n_samples) // 512 * 512


def p2_frame_numbers(n_samples: int, frame_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame numbers before the P2 boundary (training) and from it onwards (validation)."""
    boundary = p2_boundary(n_samples)
    first_eval = -(-boundary // frame_len)  # first frame that starts at or after the boundary
    return np.arange(boundary // frame_len), np.arange(first_eval, n_samples // frame_len)


@dataclass
class Split:
    train_index: np.ndarray  # (n_train, 2): scenario, frame number
    train_labels: np.ndarray  # (n_train,): 1 = damaged
    eval_index: np.ndarray  # (scenarios, n_eval): held-out frame numbers of each recording


def _balanced_training_set(
    pools: list[np.ndarray], joint: int, rng: np.random.Generator, per_class: int | None = None
):
    """Every damaged frame in the pool plus as many undamaged ones drawn from the other recordings.

    `per_class` keeps only that many damaged frames, drawn at random from the pool.
    """

    def pairs(scenario: int) -> np.ndarray:
        return np.stack([np.full(len(pools[scenario]), scenario), pools[scenario]], axis=1)

    damaged = pairs(joint)
    if per_class is not None:
        damaged = damaged[rng.choice(len(damaged), size=per_class, replace=False)]
    others = np.concatenate([pairs(s) for s in range(len(pools)) if s != joint])
    undamaged = others[rng.choice(len(others), size=len(damaged), replace=False)]
    index = np.concatenate([damaged, undamaged])
    labels = np.concatenate([np.ones(len(damaged)), np.zeros(len(undamaged))]).astype(np.int64)
    order = rng.permutation(len(index))
    return index[order], labels[order]


def split_p1(n_frames: int, joint: int, seed: int, n_scenarios: int = config.N_SCENARIOS) -> Split:
    """The paper's protocol: a random 50/50 split of the frames of every recording."""
    rng = np.random.default_rng([seed, joint])
    half = n_frames // 2
    shuffled = [rng.permutation(n_frames) for _ in range(n_scenarios)]
    pools = [np.sort(order[:half]) for order in shuffled]
    held_out = np.stack([np.sort(order[half:]) for order in shuffled])
    return Split(*_balanced_training_set(pools, joint, rng), held_out)


def split_p2(
    n_samples: int, frame_len: int, joint: int, seed: int, n_scenarios: int = config.N_SCENARIOS,
    per_class: int | None = None,
) -> Split:
    """The main protocol: train on the first 80 % of each recording, validate on the last 20 %.

    `per_class` limits the training frames of each class, to compare with P1 at the same training size.
    """
    rng = np.random.default_rng([seed, joint])
    training, validation = p2_frame_numbers(n_samples, frame_len)
    held_out = np.tile(validation, (n_scenarios, 1))
    return Split(*_balanced_training_set([training] * n_scenarios, joint, rng, per_class), held_out)


def eval_labels(joint: int, shape: tuple[int, int]) -> np.ndarray:
    """Labels for a (scenarios, frames) evaluation grid: 1 in scenario `joint`."""
    labels = np.zeros(shape, dtype=np.int64)
    labels[joint] = 1
    return labels


@dataclass
class JointData:
    x_train: np.ndarray  # (n_train, frame_len)
    y_train: np.ndarray  # (n_train,)
    x_eval: np.ndarray  # (31, n_eval, frame_len), the real 1:30 class mix
    y_eval: np.ndarray  # (31, n_eval)


def joint_data(
    signals: np.ndarray, joint: int, frame_len: int, protocol: str, seed: int, per_class: int | None = None
) -> JointData:
    """Training and held-out frames for one joint under protocol "p1" or "p2".

    `per_class` (P2 only) limits the training frames of each class.
    """
    if per_class is not None and protocol != "p2":
        raise ValueError("per_class is only available under P2")
    frames = joint_frames(signals, joint, frame_len)
    if protocol == "p1":
        split = split_p1(frames.shape[1], joint, seed, frames.shape[0])
    elif protocol == "p2":
        split = split_p2(signals.shape[-1], frame_len, joint, seed, frames.shape[0], per_class)
    else:
        raise ValueError(f"unknown protocol {protocol!r}: use 'p1' or 'p2'")
    x_train = frames[split.train_index[:, 0], split.train_index[:, 1]]
    x_eval = frames[np.arange(frames.shape[0])[:, None], split.eval_index]
    return JointData(x_train, split.train_labels, x_eval, eval_labels(joint, x_eval.shape[:2]))


def central_data(signals: np.ndarray, frame_len: int) -> JointData:
    """P2 frames for the centralized network, cut at the same times as the joint networks' frames.

    A frame holds all 30 sensors, each scaled alone, and its label is the recording: 0 undamaged,
    j damaged at joint j. Every recording gives the same number of frames, so nothing is undersampled.
    Shapes: x_train (n_train, 30, frame_len), x_eval (31, n_eval, 30, frame_len).
    """
    scenarios, channels, samples = signals.shape
    training, validation = p2_frame_numbers(samples, frame_len)
    x_train = np.empty((scenarios, len(training), channels, frame_len), dtype=np.float32)
    x_eval = np.empty((scenarios, len(validation), channels, frame_len), dtype=np.float32)
    for s in range(scenarios):  # one recording at a time: all of them together need about 1 GB
        scaled = scale_frames(cut_frames(np.asarray(signals[s]), frame_len)).swapaxes(0, 1)
        x_train[s], x_eval[s] = scaled[training], scaled[validation]
    y_train, y_eval = (np.repeat(np.arange(scenarios), len(part)) for part in (training, validation))
    return JointData(x_train.reshape(-1, channels, frame_len), y_train, x_eval, y_eval.reshape(scenarios, -1))
