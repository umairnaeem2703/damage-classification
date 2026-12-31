import pytest
import torch

from qugs import models, train


def test_paper_network_size():
    model = models.JointCNN()
    assert models.count_parameters(model) == 87150
    assert model.lengths == [128, 88, 44, 4, 1]
    assert model(torch.zeros(5, 128)).shape == (5, 2)


def test_paper_config_builds_the_paper_network():
    model = train.build_model(train.load_experiment("paper"))
    assert models.count_parameters(model) == 87150
    kinds = [type(m).__name__ for m in model.features]
    assert kinds == ["Conv1d", "Tanh", "AvgPool1d", "Conv1d", "Tanh", "AdaptiveAvgPool1d"]
    assert type(model.classifier[-1]).__name__ == "Tanh"  # MSE network: tanh outputs


def test_cross_entropy_network_has_linear_outputs():
    experiment = train.load_experiment("paper")
    experiment["train"]["loss"] = "cross_entropy"
    assert type(train.build_model(experiment).classifier[-1]).__name__ == "Linear"


def test_too_short_frame_is_rejected():
    with pytest.raises(ValueError):
        models.JointCNN(frame_len=64)


@pytest.mark.parametrize("frame_len", [128, 256, 512])
def test_same_padding_allows_any_depth(frame_len):
    model = models.JointCNN(frame_len, conv_channels=(8, 8, 8, 8), kernel_size=21, padding="same",
                            activation="relu", batch_norm=True, dropout=0.2, output_activation=False)
    assert model(torch.zeros(3, frame_len)).shape == (3, 2)


def test_init_has_zero_biases():
    for activation in ("tanh", "relu"):
        model = models.init_weights(models.JointCNN(activation=activation))
        assert all((m.bias == 0).all() for m in model.modules() if hasattr(m, "bias") and m.bias is not None)


def test_central_config_builds_the_central_network():
    model = train.build_model(train.load_experiment("central"))
    assert isinstance(model, models.CentralCNN)
    assert model(torch.zeros(3, 30, 128)).shape == (3, 31)
    assert models.count_parameters(model) == models.count_parameters(models.CentralCNN()) == 171071
