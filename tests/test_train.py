import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from qugs import config, diagnostics, evaluate, frames, models, plots, train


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


def test_updating_after_every_frame_trains():
    x, y = skewed_frames(4)
    model = models.init_weights(models.JointCNN())
    before = [p.detach().clone() for p in model.parameters()]
    train.train_model(model, x, y, quick(batch_size=1, max_epochs=1), device=torch.device("cpu"))
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_starting_range_comes_from_the_config():
    experiment = train.load_experiment("paper")
    a = experiment["model"]["init_range"]
    weights = torch.cat([p.flatten() for p in train.build_model(experiment).parameters()])
    assert 0.95 * a < weights.abs().max() <= a
    del experiment["model"]["init_range"]
    assert train.build_model(experiment).features[0].weight.abs().max() < 0.1  # Xavier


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
    # Vibration frames are centred on zero; the first loss and the activations are only typical on such input.
    centred = frames.scale_frames(np.random.default_rng(1).standard_normal((len(y), 128)))
    assert diagnostics.check_initial_loss(checks, model, centred, y, cfg)
    assert diagnostics.check_activations(checks, model, centred[::4])
    saturated = models.init_weights(models.JointCNN(), uniform_range=3.0)
    assert not diagnostics.check_activations(diagnostics.Checks(), saturated, centred[::4])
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


def test_train_joints_and_watching_does_not_change_the_model(tmp_path):
    signals = np.random.default_rng(0).standard_normal((31, 30, 2048)).astype(np.float32)
    experiment = train.load_experiment("paper")
    experiment["train"]["max_epochs"] = 2
    options = {"device": torch.device("cpu")}
    seen = []
    watched = train.train_joints(
        signals, [4, 9], experiment, "p1", runs_dir=tmp_path / "a", **options,
        monitor=lambda joint: lambda history: seen.append((joint, len(history))),
    )
    unwatched = train.train_joints(signals, [4, 9], experiment, "p1", runs_dir=tmp_path / "b", watch=False, **options)
    assert seen == [(4, 1), (4, 2), (9, 1), (9, 2)]
    assert "val_loss" in watched[4]["history"] and "val_loss" not in unwatched[4]["history"]
    for joint in (4, 9):
        for a, b in zip(watched[joint]["model"].parameters(), unwatched[joint]["model"].parameters()):
            assert torch.equal(a, b)
    table = train.joint_table(watched)
    assert list(table.index) == [4, 9] and (table["epochs"] == 2).all()
    # the curves' last held-out point and the final evaluation are the same measurement
    assert 1 - table.loc[4, "balanced_accuracy"] == pytest.approx(watched[4]["history"]["val_error"].iloc[-1], abs=1e-5)


def test_early_stopping_needs_watching(tmp_path):
    experiment = train.load_experiment("paper")
    experiment["train"]["patience"] = 3
    with pytest.raises(ValueError, match="watch"):
        train.train_joint(np.zeros((31, 30, 2048), np.float32), 1, experiment, "p2", runs_dir=tmp_path, watch=False)


def test_approval_is_yours_except_in_the_smoke_test(monkeypatch):
    checks = diagnostics.Checks()
    monkeypatch.setattr(config, "SMOKE_TEST", False)
    assert not checks.approve("go", False)
    with pytest.raises(RuntimeError):
        checks.require("go")
    assert checks.approve("go", True)
    monkeypatch.setattr(config, "SMOKE_TEST", True)
    assert checks.approve("go", False)


def test_error_grid_shows_every_value():
    import pandas as pd

    histories = {j: pd.DataFrame({"epoch": [1, 2], "train_error": [e, 0.0]}) for j, e in ((1, 0.2), (2, 0.6))}
    fig = plots.error_grid(histories)
    assert fig.axes[0].get_ylim()[1] >= 60
    plt.close(fig)


def test_epoch_timing():
    x, y = skewed_frames(16)
    model = models.init_weights(models.JointCNN())
    training, held_out = diagnostics.time_epoch(model, x, y, quick(), x[None], device=torch.device("cpu"))
    assert training > 0 and held_out > 0


def test_central_network_trains_and_is_reloaded(tmp_path):
    from synthetic import make_signals

    data = frames.central_data(make_signals(2048), 128)
    experiment = train.load_experiment("central")
    experiment["train"]["max_epochs"] = 2
    options = {"device": torch.device("cpu"), "runs_dir": tmp_path}
    first, history = train.train_central(data, experiment, **options)
    assert len(history) == 2 and "val_f1" in history
    assert (tmp_path / "central_p2" / "seed0" / "central" / "model.pt").is_file()
    calls = []
    again, saved = train.train_central(data, experiment, on_epoch=calls.append, **options)
    assert calls == [] and len(saved) == 2
    x = torch.as_tensor(data.x_train[:16])
    assert torch.equal(first(x), again(x))
    # the curves' last validation point and the final evaluation are the same measurement
    result = evaluate.evaluate_central(again, data.x_eval)
    assert 1 - result["accuracy"] == pytest.approx(saved["val_error"].iloc[-1], abs=1e-5)
    experiment["train"]["lr"] = 0.5
    with pytest.raises(ValueError, match="other settings"):
        train.train_central(data, experiment, **options)


def test_time_split_check():
    good = frames.split_p2(262144, 128, 1, 0)
    assert diagnostics.check_time_split(diagnostics.Checks(), good, 128, 262144)
    random = frames.split_p1(2048, 1, 0)
    assert not diagnostics.check_time_split(diagnostics.Checks(), random, 128, 262144)


def test_same_curves_check():
    import pandas as pd

    here = pd.DataFrame({"train_loss": [1.0, 0.8, 0.6]})
    longer = pd.DataFrame({"train_loss": [1.001, 0.8, 0.6, 0.5]})
    assert diagnostics.check_same_curves(diagnostics.Checks(), here, longer)
    assert not diagnostics.check_same_curves(diagnostics.Checks(), here, here * 1.02)


def test_p2_figures():
    import pandas as pd
    from synthetic import make_signals

    signals = make_signals(8192)
    fig = plots.p2_split(signals, 3, frames.p2_boundary(8192))
    assert len(fig.axes[0].lines) == 2
    history = pd.DataFrame({"epoch": [1, 2], "train_error": [0.2, 0.1], "val_error": [0.3, 0.7]})
    grid = plots.error_grid({1: history, 2: history})
    assert grid.axes[0].get_ylim()[1] >= 70
    series = pd.Series([0.1, 0.2], index=[1, 2])
    assert plots.paired_errors(series, series * 2, ("a", "b")).axes
    plt.close("all")


def test_run_with_fewer_training_frames_is_kept_apart(tmp_path):
    signals = np.random.default_rng(0).standard_normal((31, 30, 2048)).astype(np.float32)
    experiment = train.load_experiment("paper")
    experiment["train"]["max_epochs"] = 1
    options = {"device": torch.device("cpu"), "runs_dir": tmp_path}
    train.train_joints(signals, [5], experiment, "p2", **options)
    settings = (tmp_path / "paper_p2" / "seed0" / "joint05" / "settings.json").read_text()
    assert "per_class" not in settings  # the form of the runs made before this option existed
    with pytest.raises(ValueError, match="other settings"):
        train.train_joints(signals, [5], experiment, "p2", per_class=8, **options)
    small = train.train_joints(signals, [5], experiment, "p2", per_class=8, run_name="small", **options)
    assert len(small[5]["history"]) == 1
    _, _, data = train.train_joint(signals, 5, experiment, "p2", per_class=8, run_name="small", **options)
    assert len(data.x_train) == 16
