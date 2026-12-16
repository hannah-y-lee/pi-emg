# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import collections
import inspect
import math
from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

from emg2pose.constants import EMG_SAMPLE_RATE


def _resolve_window_size(
    window_size: int | None,
    window_size_samples: int | None,
    hop_length: int,
) -> int:
    if window_size is None:
        if window_size_samples is None:
            raise ValueError(
                "Either window_size or window_size_samples must be provided."
            )
        if hop_length <= 0:
            raise ValueError("hop_length must be positive when deriving window size")
        window_size = math.ceil(window_size_samples / hop_length)
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    return int(window_size)


##################
# TDS FEATURIZER #
##################


class Permute(nn.Module):
    """Permute the dimensions of the input tensor.
    For example:
    ```
    Permute('NTC', 'NCT') == x.permute(0, 2, 1)
    ```
    """

    def __init__(self, from_dims: str, to_dims: str) -> None:
        super().__init__()
        assert len(from_dims) == len(
            to_dims
        ), "Same number of from- and to- dimensions should be specified for"

        if len(from_dims) not in {3, 4, 5, 6}:
            raise ValueError(
                "Only 3, 4, 5, and 6D tensors supported in Permute for now"
            )

        self.from_dims = from_dims
        self.to_dims = to_dims
        self._permute_idx: list[int] = [from_dims.index(d) for d in to_dims]

    def get_inverse_permute(self) -> "Permute":
        "Get the permute operation to get us back to the original dim order"
        return Permute(from_dims=self.to_dims, to_dims=self.from_dims)

    def __repr__(self):
        return f"Permute({self.from_dims!r} => {self.to_dims!r})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(self._permute_idx)


class BatchNorm1d(nn.Module):
    """Wrapper around nn.BatchNorm1d except in NTC format"""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.permute_forward = Permute("NTC", "NCT")
        self.bn = nn.BatchNorm1d(*args, **kwargs)
        self.permute_back = Permute("NCT", "NTC")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.permute_back(self.bn(self.permute_forward(inputs)))


class EmgSpectrogramFrontEnd(nn.Module):
    """Compute a log-mean spectrogram and flatten frequency bins into channels.

    The module mirrors the functionality of the legacy ``NewLogSpectrogram`` transform,
    but it operates on GPU tensors and exposes ``kernel_size``/``stride`` so it can
    slot into the existing TDS receptive-field calculations.
    """

    DEFAULT_FREQ_BANDS: Sequence[tuple[float, float]] = (
        (31.25, 62.5),
        (62.5, 125.0),
        (125.0, 250.0),
        (250.0, 375.0),
        (375.0, 687.5),
        (687.5, 1000.0),
    )

    def __init__(
        self,
        in_channels: int,
        n_fft: int = 64,
        hop_length: int = 10,
        sample_rate: int = EMG_SAMPLE_RATE,
        freq_bands: Sequence[tuple[float, float]] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.freq_bands = tuple(freq_bands or self.DEFAULT_FREQ_BANDS)
        self.eps = eps

        self.num_fft_bins = self.n_fft // 2 + 1
        self.num_output_bins = len(self.freq_bands)
        self.out_channels = self.in_channels * self.num_output_bins

        window = torch.hann_window(self.n_fft)
        self.register_buffer("window", window, persistent=False)
        aggregation = self._build_aggregation_matrix()
        self.register_buffer("aggregation_matrix", aggregation, persistent=False)

        # Attributes used by the receptive-field computation in TdsNetwork
        self.kernel_size = self.n_fft
        self.stride = self.hop_length

    def _build_aggregation_matrix(self) -> torch.Tensor:
        aggregation = torch.zeros(self.num_output_bins, self.num_fft_bins)
        for idx, (lower_hz, upper_hz) in enumerate(self.freq_bands):
            lower_bin = int(lower_hz * self.n_fft / self.sample_rate)
            upper_bin = int(upper_hz * self.n_fft / self.sample_rate)
            if upper_hz >= self.sample_rate / 2:
                upper_bin = self.num_fft_bins
            upper_bin = max(upper_bin, lower_bin + 1)
            count = upper_bin - lower_bin
            aggregation[idx, lower_bin:upper_bin] = 1.0 / count
        return aggregation

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, channels, time = inputs.shape

        window = self.window.to(device=inputs.device, dtype=inputs.dtype)
        aggregation = self.aggregation_matrix.to(
            device=inputs.device, dtype=inputs.dtype
        )

        x = inputs.reshape(batch * channels, time)
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=False,
            normalized=True,
            return_complex=True,
        )
        spec = spec.abs().pow(2.0)
        spec = spec.reshape(batch, channels, self.num_fft_bins, -1).transpose(-2, -1)
        aggregated = torch.matmul(spec, aggregation.T)
        aggregated = torch.log10(aggregated.clamp_min(self.eps))

        # Reshape to (B, C * num_output_bins, T')
        aggregated = aggregated.permute(0, 1, 3, 2).reshape(
            batch, channels * self.num_output_bins, -1
        )
        return aggregated


class RollingTimeNorm(nn.Module):
    """Causally normalize activations along time with a rolling z-score."""

    def __init__(
        self,
        window_size: int | None = None,
        warmup: int = 125,
        eps: float = 1e-2,
        window_size_samples: int | None = None,
        hop_length: int = 1,
    ) -> None:
        super().__init__()
        self.window_size = _resolve_window_size(
            window_size=window_size,
            window_size_samples=window_size_samples,
            hop_length=hop_length,
        )
        self.warmup = int(min(warmup, self.window_size))
        self.eps = eps
        self.kernel_size = 1
        self.stride = 1

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() != 3:
            raise ValueError(
                f"RollingTimeNorm expects (B, C, T) input, got shape {inputs.shape}"
            )
        if inputs.shape[-1] == 0:
            return inputs

        B, C, T = inputs.shape
        x = inputs.permute(2, 0, 1).reshape(T, B * C)
        normalized = torch.empty_like(x)

        cumsum = x.cumsum(dim=0)
        cumsum2 = (x**2).cumsum(dim=0)

        if T <= self.warmup:
            mean = cumsum[-1] / T
            mean2 = cumsum2[-1] / T
            std = torch.sqrt((mean2 - mean**2).clamp_min(0.0) + self.eps)
            normalized = (x - mean) / std
            return normalized.reshape(T, B, C).permute(1, 2, 0)

        warmup_sum = cumsum[self.warmup - 1]
        warmup_sum2 = cumsum2[self.warmup - 1]
        warmup_mean = warmup_sum / self.warmup
        warmup_mean2 = warmup_sum2 / self.warmup
        warmup_std = torch.sqrt(
            (warmup_mean2 - warmup_mean**2).clamp_min(0.0) + self.eps
        )
        normalized[: self.warmup] = (x[: self.warmup] - warmup_mean) / warmup_std

        transition_end = min(T, self.window_size)
        for t in range(self.warmup, transition_end):
            count = t + 1
            mean = cumsum[t] / count
            mean2 = cumsum2[t] / count
            std = torch.sqrt((mean2 - mean**2).clamp_min(0.0) + self.eps)
            normalized[t] = (x[t] - mean) / std

        if T > self.window_size:
            window = self.window_size
            for t in range(window, T):
                start_idx = t - window + 1
                window_sum = cumsum[t] - (cumsum[start_idx - 1] if start_idx > 0 else 0)
                window_sum2 = cumsum2[t] - (
                    cumsum2[start_idx - 1] if start_idx > 0 else 0
                )
                window_mean = window_sum / window
                window_mean2 = window_sum2 / window
                window_std = torch.sqrt(
                    (window_mean2 - window_mean**2).clamp_min(0.0) + self.eps
                )
                normalized[t] = (x[t] - window_mean) / window_std

        return normalized.reshape(T, B, C).permute(1, 2, 0)


class RollingTimeNormFast(nn.Module):
    """Vectorized variant of ``RollingTimeNorm`` with identical semantics."""

    def __init__(
        self,
        window_size: int | None = None,
        warmup: int = 125,
        eps: float = 1e-2,
        window_size_samples: int | None = None,
        hop_length: int = 1,
    ) -> None:
        super().__init__()
        self.window_size = _resolve_window_size(
            window_size=window_size,
            window_size_samples=window_size_samples,
            hop_length=hop_length,
        )
        self.warmup = int(min(warmup, self.window_size))
        self.eps = eps
        self.kernel_size = 1
        self.stride = 1

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() != 3:
            raise ValueError(
                f"RollingTimeNormFast expects (B, C, T) input, got shape {inputs.shape}"
            )
        B, C, T = inputs.shape
        if T == 0:
            return inputs

        x = inputs.reshape(B * C, T)
        cumsum = torch.cumsum(x, dim=-1)
        cumsum2 = torch.cumsum(x**2, dim=-1)

        result = torch.empty_like(x)
        if T <= self.warmup:
            mean = cumsum[:, -1:] / T
            mean2 = cumsum2[:, -1:] / T
            std = torch.sqrt((mean2 - mean**2).clamp_min(0.0) + self.eps)
            result = (x - mean) / std
            return result.reshape(B, C, T)

        warmup_sum = cumsum[:, self.warmup - 1 : self.warmup]
        warmup_sum2 = cumsum2[:, self.warmup - 1 : self.warmup]
        warmup_mean = warmup_sum / self.warmup
        warmup_mean2 = warmup_sum2 / self.warmup
        warmup_std = torch.sqrt(
            (warmup_mean2 - warmup_mean**2).clamp_min(0.0) + self.eps
        )
        result[:, : self.warmup] = (x[:, : self.warmup] - warmup_mean) / warmup_std

        transition_end = min(T, self.window_size)
        if transition_end > self.warmup:
            idx = torch.arange(
                self.warmup, transition_end, device=x.device, dtype=torch.long
            )
            counts = (idx + 1).to(x.dtype).unsqueeze(0)
            prefix_sum = cumsum[:, idx]
            prefix_sum2 = cumsum2[:, idx]
            prefix_mean = prefix_sum / counts
            prefix_mean2 = prefix_sum2 / counts
            prefix_std = torch.sqrt(
                (prefix_mean2 - prefix_mean**2).clamp_min(0.0) + self.eps
            )
            result[:, self.warmup:transition_end] = (
                x[:, self.warmup:transition_end] - prefix_mean
            ) / prefix_std

        if T > self.window_size:
            window = self.window_size
            window_sum = cumsum[:, window:] - cumsum[:, :-window]
            window_sum2 = cumsum2[:, window:] - cumsum2[:, :-window]
            window_mean = window_sum / window
            window_mean2 = window_sum2 / window
            window_std = torch.sqrt(
                (window_mean2 - window_mean**2).clamp_min(0.0) + self.eps
            )
            result[:, window:] = (x[:, window:] - window_mean) / window_std

        return result.reshape(B, C, T)


class Conv1dBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        norm_type: Literal["layer", "batch", "none"] = "layer",
        dropout: float = 0.0,
    ):
        """A 1D convolution with padding so the input and output lengths match."""

        super().__init__()

        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

        layers = {}
        layers["conv1d"] = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )

        if norm_type == "batch":
            layers["norm"] = BatchNorm1d(out_channels)

        layers["relu"] = nn.ReLU(inplace=True)
        layers["dropout"] = nn.Dropout(dropout)

        self.conv = nn.Sequential(
            *[layers[key] for key in layers if layers[key] is not None]
        )

        if norm_type == "layer":
            self.norm = nn.LayerNorm(normalized_shape=out_channels)

    def forward(self, x):
        x = self.conv(x)
        if self.norm_type == "layer":
            x = self.norm(x.swapaxes(-1, -2)).swapaxes(-1, -2)
        return x


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()

        assert kernel_width % 2, "kernel_width must be odd."
        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
            dilation=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            groups=1,
            bias=True,
        )
        self.relu = nn.ReLU(inplace=True)
        self.layer_norm = nn.LayerNorm(channels * width)

        self.channels = channels
        self.width = width

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:

        B, C, T = inputs.shape  # BCT

        # BCT -> BcwT
        x = inputs.reshape(B, self.channels, self.width, T)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(B, C, -1)  # BcwT -> BCT

        # Skip connection after downsampling
        T_out = x.shape[-1]
        x = x + inputs[..., -T_out:]

        # Layer norm over C
        x = self.layer_norm(x.swapaxes(-1, -2)).swapaxes(-1, -2)

        return x


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(inplace=True),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:

        x = inputs
        x = x.swapaxes(-1, -2)  # BCT -> BTC
        x = self.fc_block(x)
        x = x.swapaxes(-1, -2)  # BTC -> BCT
        x += inputs

        # Layer norm over C
        x = self.layer_norm(x.swapaxes(-1, -2)).swapaxes(-1, -2)

        return x


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()
        self.kernel_width = kernel_width
        self.num_blocks = len(block_channels)

        assert len(block_channels) > 0
        tds_conv_blocks = []
        for channels in block_channels:
            feature_width = num_features // channels
            assert (
                num_features % channels == 0
            ), f"block_channels {channels} must evenly divide num_features {num_features}"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, feature_width, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


class TdsStage(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,
        in_conv_kernel_width: int = 5,
        in_conv_stride: int = 1,
        num_blocks: int = 1,
        channels: int = 8,
        feature_width: int = 2,
        kernel_width: int = 1,
        out_channels: int | None = None,
    ):
        super().__init__()
        """Stage of several TdsBlocks preceded by a non-separable sub-sampling conv.

        The initial (and optionally sub-sampling) conv layer maps the number of
        input channels to the corresponding internal width used by the residual TDS
        blocks.

        Follows the multi-stage network construction from
        https://arxiv.org/abs/1904.02619.
        """

        layers: collections.OrderedDict[str, nn.Module] = collections.OrderedDict()

        C = channels * feature_width

        self.out_channels = out_channels

        # Conv1d block
        if in_conv_kernel_width > 0:
            layers["conv1dblock"] = Conv1dBlock(
                in_channels,
                C,
                kernel_size=in_conv_kernel_width,
                stride=in_conv_stride,
            )
        elif in_channels != C:
            # Check that in_channels is consistent with TDS
            # channels and feature width
            raise ValueError(
                f"in_channels ({in_channels}) must equal channels *"
                f" feature_width ({channels} * {feature_width}) if"
                " in_conv_kernel_width is not positive."
            )

        # TDS block
        layers["tds_block"] = TDSConvEncoder(
            num_features=C,
            block_channels=[channels] * num_blocks,
            kernel_width=kernel_width,
        )

        # Linear projection
        if out_channels is not None:
            self.linear_layer = nn.Linear(channels * feature_width, out_channels)

        self.layers = nn.Sequential(layers)

    def forward(self, x):
        x = self.layers(x)
        if self.out_channels is not None:
            x = self.linear_layer(x.swapaxes(-1, -2)).swapaxes(-1, -2)

        return x


class TdsNetwork(nn.Module):
    def __init__(
        self, conv_blocks: Sequence[nn.Module], tds_stages: Sequence[TdsStage]
    ):
        super().__init__()
        self.layers = nn.Sequential(*conv_blocks, *tds_stages)
        self.left_context = self._get_left_context(conv_blocks, tds_stages)
        self.right_context = 0

    def forward(self, x, **kwargs):
        for layer in self.layers:
            if hasattr(layer, 'forward'):
                sig = inspect.signature(layer.forward)
            elif hasattr(layer, '__call__'):  # noqa: B004
                sig = inspect.signature(layer.__call__)
            else:
                sig = inspect.signature(layer)
            # Filter kwargs to only pass what the layer actually accepts
            layer_kwargs = {
                k: v for k, v in kwargs.items() 
                    if k in sig.parameters
            }
            x = layer(x, **layer_kwargs)
        return x

    def _get_left_context(self, conv_blocks, tds_stages) -> int:
        left, stride = 0, 1

        for conv_block in conv_blocks:
            left, stride = self._accumulate_conv_context(conv_block, left, stride)

        for tds_stage in tds_stages:
            if not isinstance(tds_stage, TdsStage):
                continue

            conv_block = tds_stage.layers.conv1dblock
            left, stride = self._accumulate_conv_context(conv_block, left, stride)

            tds_block = tds_stage.layers.tds_block
            for _ in range(tds_block.num_blocks):
                left += (tds_block.kernel_width - 1) * stride

        return left

    @staticmethod
    def _accumulate_conv_context(
        module: nn.Module, left: int, stride: int
    ) -> tuple[int, int]:
        kernel_size = getattr(module, "kernel_size", None)
        module_stride = getattr(module, "stride", None)
        if kernel_size is None or module_stride is None:
            raise AttributeError(
                f"{module.__class__.__name__} must define kernel_size and stride "
                "to be used in TdsNetwork."
            )
        if isinstance(kernel_size, Sequence):
            if len(kernel_size) != 1:
                raise ValueError(
                    f"Expected scalar kernel_size, got {kernel_size} "
                    f"from module {module.__class__.__name__}"
                )
            kernel_size = kernel_size[0]
        left += (kernel_size - 1) * stride
        stride *= module_stride
        return left, stride


#############
# NEUROPOSE #
#############


class EncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        max_pool_size: tuple[int, int],
        dropout_rate: float = 0.05,
    ):
        super().__init__()

        conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding="same",
        )
        bn = nn.BatchNorm2d(num_features=out_channels)
        relu = nn.ReLU()
        dropout = nn.Dropout(dropout_rate)
        maxpool = nn.MaxPool2d(kernel_size=max_pool_size, stride=max_pool_size)
        self.network = nn.Sequential(conv, bn, relu, dropout, maxpool)

    def forward(self, x):
        return self.network(x)


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        num_convs: int,
        dropout_rate: float = 0.05,
    ):
        super().__init__()

        def _conv(in_channels: int, out_channels: int):
            """Single convolution block."""
            return [
                nn.Conv2d(in_channels, out_channels, kernel_size, padding="same"),
                nn.BatchNorm2d(num_features=out_channels),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]

        modules = [*_conv(in_channels, out_channels)]
        for _ in range(num_convs - 1):
            modules += _conv(out_channels, out_channels)

        self.network = nn.Sequential(*modules)

    def forward(self, x):
        return x + self.network(x)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        upsampling: tuple[int, int],
        dropout_rate: float = 0.05,
    ):
        super().__init__()

        conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding="same",
        )
        bn = nn.BatchNorm2d(num_features=out_channels)
        relu = nn.ReLU()
        dropout = nn.Dropout(dropout_rate)
        scale_factor = (float(upsampling[0]), float(upsampling[1]))
        upsample = nn.Upsample(scale_factor=scale_factor, mode="nearest")

        self.network = nn.Sequential(conv, bn, relu, dropout, upsample)
        self.out_channels = out_channels

    def forward(self, x):
        return self.network(x)


class NeuroPose(nn.Module):
    def __init__(
        self,
        encoder_blocks: list[EncoderBlock],
        residual_blocks: list[ResidualBlock],
        decoder_blocks: list[DecoderBlock],
        linear_in_channels: int,
        out_channels: int = 22,
    ):
        super().__init__()
        self.network = nn.Sequential(*encoder_blocks, *residual_blocks, *decoder_blocks)
        self.linear = nn.Linear(linear_in_channels, out_channels)
        self.left_context = 0
        self.right_context = 0

    def forward(self, x):
        # Neuropose uses 2D convolutions over time and space, so we add a new
        # channel dimension corresponding to the network features.
        x = x[:, None].swapaxes(-1, -2)  # BCT -> BCtc
        x = self.network(x)
        x = x.swapaxes(-2, -3).flatten(-2)  # BCtc -> BTC
        return self.linear(x).swapaxes(-1, -2)  # BTC -> BCT


############
# DECODERS #
############


class MLP(nn.Module):
    """Basic MLP with optional scaling of the final output."""

    def __init__(
        self,
        in_channels: int,
        layer_sizes: list[int],
        out_channels: int,
        layer_norm: bool = False,
        scale: float = 1.0,
    ):
        super().__init__()

        sizes = [in_channels] + layer_sizes
        layers = []
        for in_size, out_size in zip(sizes[:-1], sizes[1:]):
            layers.append(nn.Linear(in_size, out_size))
            if layer_norm:
                layers.append(nn.LayerNorm(out_size))
            layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(sizes[-1], out_channels))

        self.mlp = nn.Sequential(*layers)
        self.scale = scale

    def forward(self, x):
        # x is (batch, channel)
        return self.mlp(x) * self.scale


class SequentialLSTM(nn.Module):
    """
    LSTM where each forward() call computes only a single time step, to be compatible
    looping over time manually.

    NOTE: Need to manually reset the state in outer context after each trajectory!
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_size: int,
        num_layers: int = 1,
        scale: float = 1.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(in_channels, hidden_size, num_layers, batch_first=True)
        self.hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        self.mlp_out = nn.Sequential(
            nn.LeakyReLU(), nn.Linear(hidden_size, out_channels)
        )
        self.scale = scale

    def reset_state(self):
        self.hidden = None

    def forward(self, x):
        """Forward pass for a single time step, where x is (batch, channel.)"""

        if self.hidden is None:
            # Initialize hidden state with zeros
            batch_size = x.size(0)
            device = x.device
            size = (self.num_layers, batch_size, self.hidden_size)
            self.hidden = (torch.zeros(*size).to(device), torch.zeros(*size).to(device))

        out, self.hidden = self.lstm(x[:, None], self.hidden)
        return self.mlp_out(out[:, 0]) * self.scale

    def _non_sequential_forward(self, x):
        """Non-sequential forward pass, where x is (batch, time, channel)."""
        return self.mlp_out(self.lstm(x)[0]) * self.scale


class LinearHead(nn.Module):
    """Linear projection with optional output scaling."""

    def __init__(self, in_channels: int, out_channels: int, scale: float = 1.0):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * self.scale


from emg2pose.mapping import SampleMap, UserMap


class McLayerSequentialLSTM(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_size: int,
        num_layers: int = 1,
        scale: float = 1.0,
        user_p: float | None = None,
        sample_p: float | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(in_channels, hidden_size, num_layers, batch_first=True)
        self.hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        self.mlp_out = nn.Sequential(
            nn.LeakyReLU(), nn.Linear(hidden_size, out_channels)
        )
        self.scale = scale
        self.user_map = UserMap(
            n_channels=hidden_size,
            max_users=317,
            split_side=True,
            diag=True,
            learn_default=True,
            p=user_p,
        ) if user_p is not None else None
        self.sample_map = SampleMap(
            n_channels=hidden_size,
            max_users=240686,
            split_side=False,
            diag=True,
            learn_default=True,
            p=sample_p,
        ) if sample_p is not None else None
        return  # noqa: PLR1711

    def reset_state(self):
        self.hidden = None

    def forward(
        self,
        x: torch.Tensor,
        user_idx: torch.Tensor | None = None,
        sample_idx: torch.Tensor | None = None,
    ):
        """Forward pass for a single time step, where x is (batch, channel.)"""

        if self.hidden is None:
            # Initialize hidden state with zeros
            batch_size = x.size(0)
            device = x.device
            size = (self.num_layers, batch_size, self.hidden_size)
            self.hidden = (torch.zeros(*size).to(device), torch.zeros(*size).to(device))

        out, self.hidden = self.lstm(x[:, None], self.hidden)
        h = out[:, 0] # BC

        h = h[:, :, None]
        if self.user_map is not None:
            h = self.user_map(h, user_idx)
        if self.sample_map is not None:
            h = self.sample_map(h, sample_idx)
        h = h[:, :, 0]

        return self.mlp_out(h) * self.scale

    def _non_sequential_forward(
        self,
        x: torch.Tensor,
        user_idx: torch.Tensor | None = None,
        sample_idx: torch.Tensor | None = None,
    ):
        """Non-sequential forward pass, where x is (batch, time, channel)."""
        h: torch.Tensor = self.lstm(x)[0]
        
        h = h.permute((0, 2, 1))
        if self.user_map is not None:
            h = self.user_map(h, user_idx)
        if self.sample_map is not None:
            h = self.sample_map(h, sample_idx)
        h = h.permute((0, 2, 1))

        return self.mlp_out(h) * self.scale
