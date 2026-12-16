# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Sequence as TypingSequence, TypeVar

import numpy as np
import torch


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ExtractToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    field: str = "emg"

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(data[self.field])


@dataclass
class RotationAugmentation:
    """Rotate EMG along the channel dimension by a random integer."""

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        rotation = np.random.choice([-1, 0, 1])
        return torch.roll(data, rotation, dims=-1)


@dataclass
class ChannelDownsampling:
    """Downsample number of emg channels."""

    downsampling: int = 2

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        return data[:, :: self.downsampling]


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class ElectrodeDropout:
    """Randomly zero out entire electrode channels with varying drop probabilities."""

    drop_probs: TypingSequence[float] = (0.0, 0.5, 0.75)
    mode_override: int | None = None

    def __post_init__(self) -> None:
        if len(self.drop_probs) == 0:
            raise ValueError("drop_probs must contain at least one probability.")
        for prob in self.drop_probs:
            if prob < 0 or prob > 1:
                raise ValueError(f"drop probability {prob} must be in [0, 1].")
        if self.mode_override is not None:
            if not 0 <= self.mode_override < len(self.drop_probs):
                raise ValueError("mode_override must index drop_probs.")

    def _choose_mode(self, device: torch.device) -> float:
        if self.mode_override is not None:
            return float(self.drop_probs[self.mode_override])
        idx = torch.randint(len(self.drop_probs), (1,), device=device).item()
        return float(self.drop_probs[idx])

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        if data.numel() == 0:
            return data
        prob = self._choose_mode(data.device)
        if prob <= 0:
            return data
        C = data.shape[-1]
        keep_mask = (torch.rand(C, device=data.device) > prob).to(data.dtype)
        if keep_mask.sum() == 0:
            keep_mask[torch.randint(C, (1,), device=data.device)] = 1
        return data * keep_mask
