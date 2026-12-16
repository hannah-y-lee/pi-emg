# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import torch

from emg2pose.networks import (
    EmgSpectrogramFrontEnd,
    RollingTimeNorm,
    RollingTimeNormFast,
    TdsNetwork,
    TdsStage,
)


def test_emg_spectrogram_front_end_shape():
    frontend = EmgSpectrogramFrontEnd(in_channels=4, n_fft=32, hop_length=8)
    inputs = torch.randn(2, 4, 160)
    outputs = frontend(inputs)
    expected_frames = 1 + (inputs.shape[-1] - frontend.n_fft) // frontend.hop_length
    assert outputs.shape == (
        inputs.shape[0],
        frontend.out_channels,
        expected_frames,
    )
    assert torch.isfinite(outputs).all()


def test_tds_network_includes_front_end_receptive_field():
    frontend = EmgSpectrogramFrontEnd(in_channels=1, n_fft=16, hop_length=4)
    stage = TdsStage(
        in_channels=frontend.out_channels,
        in_conv_kernel_width=5,
        in_conv_stride=2,
        num_blocks=1,
        channels=2,
        feature_width=3,
        kernel_width=3,
    )

    network = TdsNetwork(conv_blocks=[frontend], tds_stages=[stage])

    expected_left_context = (frontend.n_fft - 1) + (5 - 1) * 4 + (3 - 1) * (4 * 2)
    assert network.left_context == expected_left_context


def _reference_rolling_norm(x: torch.Tensor, window: int, warmup: int, eps: float):
    B, C, T = x.shape
    result = torch.empty_like(x)
    warmup = min(max(1, warmup), window)
    for b in range(B):
        for c in range(C):
            series = x[b, c]
            if T <= warmup:
                mean = series[:T].mean()
                std = torch.sqrt(((series[:T] - mean) ** 2).mean() + eps)
                result[b, c] = (series - mean) / std
                continue
            warm_mean = series[:warmup].mean()
            warm_std = torch.sqrt(((series[:warmup] - warm_mean) ** 2).mean() + eps)
            result[b, c, :warmup] = (series[:warmup] - warm_mean) / warm_std
            transition_end = min(T, window)
            for t in range(warmup, transition_end):
                segment = series[: t + 1]
                mean = segment.mean()
                std = torch.sqrt(((segment - mean) ** 2).mean() + eps)
                result[b, c, t] = (series[t] - mean) / std
            if T > window:
                for t in range(window, T):
                    segment = series[t - window + 1 : t + 1]
                    mean = segment.mean()
                    std = torch.sqrt(((segment - mean) ** 2).mean() + eps)
                    result[b, c, t] = (series[t] - mean) / std
    return result


def test_rolling_time_norm_matches_reference():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 50)
    module = RollingTimeNorm(window_size=20, warmup=7, eps=1e-3)
    out = module(x)
    ref = _reference_rolling_norm(x, window=20, warmup=7, eps=1e-3)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)


def test_rolling_time_norm_fast_matches_slow():
    torch.manual_seed(1)
    x = torch.randn(3, 5, 80)
    kwargs = {"window_size": 30, "warmup": 10, "eps": 1e-3}
    slow = RollingTimeNorm(**kwargs)
    fast = RollingTimeNormFast(**kwargs)
    assert torch.allclose(slow(x), fast(x), atol=1e-6, rtol=1e-5)
