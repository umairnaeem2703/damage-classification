"""The compact 1D CNN of Abdeljaber et al. (2017) and the centralized baseline."""

from __future__ import annotations

from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}
POOLING = {"avg": (nn.AvgPool1d, nn.AdaptiveAvgPool1d), "max": (nn.MaxPool1d, nn.AdaptiveMaxPool1d)}


class JointCNN(nn.Module):
    """Convolution layers (the last one reduced to one value per filter), then dense layers.

    The defaults are the paper's network: two convolutions (64 and 32 filters, kernel 41,
    subsampling 2 by averaging), two dense layers of 10 and 2 outputs. Without padding the
    lengths go 128 -> 88 -> 44 -> 4 -> 1, giving 87,150 parameters.
    """

    def __init__(
        self,
        frame_len: int = 128,
        in_channels: int = 1,
        conv_channels: tuple[int, ...] = (64, 32),
        kernel_size: int = 41,
        pool_size: int = 2,
        dense: tuple[int, ...] = (10, 10),
        n_outputs: int = 2,
        activation: str = "tanh",
        pooling: str = "avg",
        padding: str = "none",
        dropout: float = 0.0,
        batch_norm: bool = False,
        output_activation: bool = True,
    ):
        super().__init__()
        if padding not in ("none", "same"):
            raise ValueError("padding must be 'none' or 'same'")
        act = ACTIVATIONS[activation]
        pool, global_pool = POOLING[pooling]
        self.activation_name = activation
        self.lengths = [frame_len]  # signal length after each convolution and subsampling

        features: list[nn.Module] = []
        channels, length = in_channels, frame_len
        for i, width in enumerate(conv_channels):
            features.append(nn.Conv1d(channels, width, kernel_size, padding="same" if padding == "same" else 0))
            if padding == "none":
                length -= kernel_size - 1
            if length < 1:
                raise ValueError(f"convolution {i + 1} leaves no samples (frame {frame_len}, kernel {kernel_size})")
            self.lengths.append(length)
            if batch_norm:
                features.append(nn.BatchNorm1d(width))
            features.append(act())
            if i == len(conv_channels) - 1:
                features.append(global_pool(1))
                length = 1
            else:
                features.append(pool(pool_size))
                length //= pool_size
                if length < 1:
                    raise ValueError(f"subsampling {i + 1} leaves no samples (frame {frame_len})")
            self.lengths.append(length)
            channels = width
        self.features = nn.Sequential(*features)

        classifier: list[nn.Module] = []
        for width in dense:
            classifier += [nn.Linear(channels, width), act()]
            if dropout > 0:
                classifier.append(nn.Dropout(dropout))
            channels = width
        classifier.append(nn.Linear(channels, n_outputs))
        if output_activation:
            classifier.append(act())
        self.classifier = nn.Sequential(*classifier)

    def forward(self, x):
        if x.ndim == 2:  # (batch, frame) -> (batch, 1 channel, frame)
            x = x.unsqueeze(1)
        return self.classifier(self.features(x).flatten(1))


class CentralCNN(JointCNN):
    """One network for the whole structure: 30 input channels, 31 classes (0 = undamaged).

    The paper has no such model. The wider dense layers are our choice, because 10 neurons
    are a narrow bottleneck in front of 31 classes.
    """

    def __init__(self, in_channels: int = 30, n_outputs: int = 31, dense: tuple[int, ...] = (64, 64), **kwargs):
        super().__init__(in_channels=in_channels, n_outputs=n_outputs, dense=dense, **kwargs)


def init_weights(model: nn.Module, uniform_range: float | None = None) -> nn.Module:
    """He initialization for ReLU networks, Xavier for tanh and sigmoid; zero biases.

    With `uniform_range` a, weights and biases are drawn from U(-a, a) instead, as in the
    paper's Appendix A.
    """
    relu = getattr(model, "activation_name", "tanh") == "relu"
    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            if uniform_range is not None:
                nn.init.uniform_(module.weight, -uniform_range, uniform_range)
                nn.init.uniform_(module.bias, -uniform_range, uniform_range)
                continue
            if relu:
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
