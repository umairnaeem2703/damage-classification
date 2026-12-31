import numpy as np
import pytest
import torch

from qugs import config, diagnostics, frames, models, train


def skewed_frames(n_per_class=64, seed=0):
    """An easy two-class problem: class 1 is mostly low with a few high spikes."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.random((n_per_class, 128)), rng.random((n_per_class, 128)) ** 6])
    y = np.repeat([0, 1], n_per_class)
    return frames.scale_frames(x), y


def quick(**changes):
    return train.TrainConfig(**{"lr": 0.005, "max_epochs": 40, **changes})


def test_learning_rate_rule():
    rule = train.AdaptiveLR(0.001)
    rates = [rule.step(loss) for loss in (1.0, 0.9, 0.95, 0.95, 0.5)]
    expected = [0.001]  # nothing to compare with yet
    for factor in (1.05, 0.7, 0.7, 1.05):  # fell, rose, unchanged, fell
        expected.append(expected[-1] * factor)
    assert rates == pytest.approx(expected)


def test_mse_is_summed_over_outputs():
    outputs, y = torch.zeros(1, 2), torch.tensor([1])
    assert train.sample_losses(outputs, y, train.TrainConfig()).item() == pytest.approx(1.0)
    assert train.sample_losses(outputs, y, train.TrainConfig(target_low=-1.0)).item() == pytest.approx(2.0)


def test_training_learns_and_stops_at_the_error_target():
    x, y = skewed_frames()
    config.set_seed(0)
    model = models.init_weights(models.JointCNN())
    history = train.train_model(model, x, y, quick(), x, y, device=torch.device("cpu"))
    assert history[-1]["train_error"] <= 0.01
    assert len(history) < 40
    assert history[-1]["val_f1"] >= 0.99
    assert history[0]["lr"] == 0.005


def test_patience_needs_validation():
    x, y = skewed_frames(4)
    with pytest.raises(ValueError):
        train.train_model(models.JointCNN(), x, y, train.TrainConfig(patience=3))


def test_finished_joint_is_reloaded(tmp_path):
    signals = np.random.default_rng(0).standard_normal((31, 30, 2048)).astype(np.float32)
    experiment = train.load_experiment("paper")
    experiment["train"]["max_epochs"] = 2
    cpu = torch.device("cpu")
    first, history, data = train.train_joint(signals, 5, experiment, "p2", device=cpu, runs_dir=tmp_path)
    calls = []
    again, saved, _ = train.train_joint(
        signals, 5, experiment, "p2", device=cpu, runs_dir=tmp_path, on_epoch=calls.append
    )
    assert calls == [] and len(saved) == len(history) == 2
    x = torch.as_tensor(data.x_train)
    assert torch.equal(first(x), again(x))
    assert (tmp_path / "paper_p2" / "seed0" / "joint05" / "history.csv").is_file()

    experiment["train"]["lr"] = 0.5
    with pytest.raises(ValueError, match="other settings"):
        train.train_joint(signals, 5, experiment, "p2", device=cpu, runs_dir=tmp_path)


def test_p1_cannot_use_early_stopping(tmp_path):
    experiment = train.load_experiment("paper")
    experiment["train"]["patience"] = 3
    with pytest.raises(ValueError, match="test set"):
        train.train_joint(np.zeros((31, 30, 2048), np.float32), 1, experiment, "p1", runs_dir=tmp_path)


def test_checks_block_until_passed():
    checks = diagnostics.Checks()
    x, y = skewed_frames(8)
    with pytest.raises(RuntimeError):
        checks.require("inputs")
    assert not diagnostics.check_inputs(checks, x * 2, y)
    with pytest.raises(RuntimeError):
        checks.require("inputs")
    assert diagnostics.check_inputs(checks, x, y)
    checks.require("inputs")


def test_diagnostics_on_an_easy_problem():
    checks = diagnostics.Checks()
    x, y = skewed_frames()
    cfg = quick()
    experiment = train.load_experiment("paper")
    config.set_seed(0)
    model = train.build_model(experiment)
    # Vibration frames are centred on zero; the first loss is only near 1 on such input.
    centred = frames.scale_frames(np.random.default_rng(1).standard_normal((len(y), 128)))
    assert diagnostics.check_initial_loss(checks, model, centred, y, cfg)
    assert diagnostics.check_activations(checks, model, x[::4])
    diagnostics.check_overfit(checks, lambda: train.build_model(experiment), x, y, cfg)
    checks.require("initial loss", "active units", "overfit 64 frames")


def test_curve_hints():
    def run(train_errors, val_losses):
        return [
            {"epoch": i + 1, "train_loss": 1 / (i + 1), "train_error": e, "val_loss": v, "val_error": e}
            for i, (e, v) in enumerate(zip(train_errors, val_losses))
        ]

    assert "Too few" in diagnostics.diagnose_curves(run([0.5], [1]))
    assert "good fit" in diagnostics.diagnose_curves(run([0.3, 0.1, 0.01], [0.9, 0.5, 0.2]))
    assert "overfitting" in diagnostics.diagnose_curves(run([0.3, 0.1, 0.01], [0.5, 0.2, 0.6]))
    assert "underfitting" in diagnostics.diagnose_curves(run([0.5, 0.4, 0.3], [0.9, 0.8, 0.7]))
