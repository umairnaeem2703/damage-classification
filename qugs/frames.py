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


@dataclass
class Split:
    train_index: np.ndarray  # (n_train, 2): scenario, frame number
    train_labels: np.ndarray  # (n_train,): 1 = damaged
    eval_index: np.ndarray  # (scenarios, n_eval): held-out frame numbers of each recording


def _balanced_training_set(pools: list[np.ndarray], joint: int, rng: np.random.Generator):
    """Every damaged frame in the pool plus as many undamaged ones drawn from the other recordings."""

    def pairs(scenario: int) -> np.ndarray:
        return np.stack([np.full(len(pools[scenario]), scenario), pools[scenario]], axis=1)

    damaged = pairs(joint)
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
    n_samples: int, frame_len: int, joint: int, seed: int, n_scenarios: int = config.N_SCENARIOS
) -> Split:
    """The main protocol: train on the first 80 % of each recording, validate on the last 20 %."""
    rng = np.random.default_rng([seed, joint])
    boundary = p2_boundary(n_samples)
    pools = [np.arange(boundary // frame_len)] * n_scenarios
    first_eval = -(-boundary // frame_len)  # first frame that starts at or after the boundary
    held_out = np.tile(np.arange(first_eval, n_samples // frame_len), (n_scenarios, 1))
    return Split(*_balanced_training_set(pools, joint, rng), held_out)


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


def joint_data(signals: np.ndarray, joint: int, frame_len: int, protocol: str, seed: int) -> JointData:
    """Training and held-out frames for one joint under protocol "p1" or "p2"."""
    frames = joint_frames(signals, joint, frame_len)
    if protocol == "p1":
        split = split_p1(frames.shape[1], joint, seed, frames.shape[0])
    elif protocol == "p2":
        split = split_p2(signals.shape[-1], frame_len, joint, seed, frames.shape[0])
    else:
        raise ValueError(f"unknown protocol {protocol!r}: use 'p1' or 'p2'")
    x_train = frames[split.train_index[:, 0], split.train_index[:, 1]]
    x_eval = frames[np.arange(frames.shape[0])[:, None], split.eval_index]
    return JointData(x_train, split.train_labels, x_eval, eval_labels(joint, x_eval.shape[:2]))


def central_frames(signals: np.ndarray, frame_len: int) -> np.ndarray:
    """All 30 sensors together: (31, frames, 30, frame_len), each channel of a frame scaled alone."""
    scenarios, channels, samples = signals.shape
    out = np.empty((scenarios, samples // frame_len, channels, frame_len), dtype=np.float32)
    for s in range(scenarios):  # one recording at a time keeps the peak memory low
        out[s] = scale_frames(cut_frames(np.asarray(signals[s]), frame_len)).swapaxes(0, 1)
    return out
