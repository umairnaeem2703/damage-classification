import numpy as np
import pytest

from qugs import frames
from synthetic import make_signals

FULL = 262144


def pairs(index):
    return set(map(tuple, index.tolist()))


def held_out_pairs(split):
    return {(s, int(f)) for s, row in enumerate(split.eval_index) for f in row}


def test_paper_frame_counts():
    assert frames.cut_frames(np.zeros(FULL), 128).shape == (2048, 128)
    p1 = frames.split_p1(2048, joint=7, seed=0)
    assert np.bincount(p1.train_labels).tolist() == [1024, 1024]
    assert p1.eval_index.shape == (31, 1024)  # 1,024 damaged against 30,720 undamaged


def test_p2_boundary_and_counts():
    assert frames.p2_boundary(FULL) == 209408
    p2 = frames.split_p2(FULL, 128, joint=7, seed=0)
    assert np.bincount(p2.train_labels).tolist() == [1636, 1636]
    assert p2.eval_index.shape == (31, 412)


@pytest.mark.parametrize("frame_len", frames.FRAME_LENGTHS)
def test_p2_has_no_overlap(frame_len):
    split = frames.split_p2(FULL, frame_len, joint=3, seed=1)
    assert (split.train_index[:, 1] + 1).max() * frame_len <= 209408
    assert split.eval_index.min() * frame_len == 209408
    assert not pairs(split.train_index) & held_out_pairs(split)


def test_p1_has_no_overlap():
    split = frames.split_p1(2048, joint=3, seed=1)
    assert len(pairs(split.train_index)) == len(split.train_index)  # no frame twice
    assert not pairs(split.train_index) & held_out_pairs(split)


@pytest.mark.parametrize("protocol", ["p1", "p2"])
def test_classes_come_from_the_right_recordings(protocol):
    signals = make_signals(4096)
    data = frames.joint_data(signals, 4, 128, protocol, seed=0)
    split = frames.split_p1(32, 4, 0) if protocol == "p1" else frames.split_p2(4096, 128, 4, 0)
    assert set(split.train_index[split.train_labels == 1, 0]) == {4}
    assert 4 not in split.train_index[split.train_labels == 0, 0]
    assert data.y_eval.sum() == data.y_eval.shape[1] and data.y_eval[4].all()
    # joint 4 reads only sensor 4
    own = frames.scale_frames(frames.cut_frames(signals[:, 3], 128))
    assert np.array_equal(data.x_eval[4], own[4, split.eval_index[4]])


def test_splits_depend_on_seed_and_joint():
    first = frames.split_p1(64, 1, 0).train_index
    assert np.array_equal(first, frames.split_p1(64, 1, 0).train_index)
    assert not np.array_equal(first, frames.split_p1(64, 1, 1).train_index)


def test_scaling_matches_the_authors_formula():
    x = np.random.default_rng(0).normal(3, 2, size=(5, 128)).astype(np.float32)
    low, high = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    expected = ((x - low) / (high - low) - 0.5) * 2  # normalize.m
    scaled = frames.scale_frames(x)
    assert np.allclose(scaled, expected, atol=1e-6)
    assert np.allclose(scaled.min(axis=1), -1) and np.allclose(scaled.max(axis=1), 1)


def test_constant_frame_becomes_zeros():
    assert np.array_equal(frames.scale_frames(np.full((2, 128), 0.3)), np.zeros((2, 128)))


def test_central_data_keeps_time_sensor_and_label():
    signals = make_signals(2048)  # boundary at sample 1536: 12 training and 4 validation frames
    central = frames.central_data(signals, 128)
    assert central.x_train.shape == (31 * 12, 30, 128) and central.x_eval.shape == (31, 4, 30, 128)
    assert np.bincount(central.y_train).tolist() == [12] * 31
    assert (central.y_eval == np.arange(31)[:, None]).all()
    assert central.y_train[2 * 12 + 5] == 2
    assert np.array_equal(central.x_train[2 * 12 + 5, 9], frames.scale_frames(signals[2, 9, 5 * 128 : 6 * 128]))
    assert np.array_equal(central.x_eval[30, 0, 0], frames.scale_frames(signals[30, 0, 1536:1664]))


def test_central_and_joint_networks_are_validated_on_the_same_frames():
    signals = make_signals(4096)
    central = frames.central_data(signals, 128)
    for joint in (1, 17):
        own = frames.joint_data(signals, joint, 128, "p2", seed=0)
        assert np.array_equal(central.x_eval[:, :, joint - 1], own.x_eval)


def test_p2_with_fewer_training_frames():
    full, reduced = (frames.split_p2(FULL, 128, 7, 0, per_class=n) for n in (None, 1024))
    assert np.bincount(reduced.train_labels).tolist() == [1024, 1024]
    assert np.array_equal(reduced.eval_index, full.eval_index)  # same validation frames
    assert len(pairs(reduced.train_index)) == 2048  # no frame twice
    assert set(reduced.train_index[reduced.train_labels == 1, 0]) == {7}
    assert 7 not in reduced.train_index[reduced.train_labels == 0, 0]
    # drawn from the whole training part, not only from its start
    assert reduced.train_index[reduced.train_labels == 1, 1].max() > 1500
    assert (reduced.train_index[:, 1] < 1636).all()
    with pytest.raises(ValueError, match="only available under P2"):
        frames.joint_data(make_signals(4096), 1, 128, "p1", 0, per_class=8)
