
import math

import torch
from torch import nn


class RandMap(nn.Module):
    def __init__(
        self,
        n_channels: int = 0,
        p: float = 0.0, # probability of no noise
        w_std: float = 1.0,
        b_std: float = 1.0,
        warmup_steps: int | None = None
    ):
        super().__init__()
        self.p = p
        self.scale = nn.Parameter(torch.ones(n_channels))
        self.w_std = w_std
        self.b_std = b_std

        self.kernel_size = 1 # for TDS compatibility
        self.stride = 1 # for TDS compatibility
        self.warmup_steps = warmup_steps
        self.total_training_steps = 0
        return  # noqa: PLR1711
    
    def forward(self, x: torch.Tensor):
        B, C, T = x.shape  # noqa: RUF059
        if not self.training:
            return self.scale[None, :, None] * x
        
        w = self.w_std * torch.randn((B, C, C), device=x.device)
        b = self.b_std * torch.randn((B, C, 1), device=x.device)

        wxb = w@x + b
        mask = (torch.rand((B,), device=x.device) >= self.p) # If True: keep wxb.
        wxb = mask[:, None, None] * wxb

        if self.warmup_steps is not None:
            progress = min(self.total_training_steps / self.warmup_steps, 1.0)
            wxb_scale = 0.5 - 0.5 * math.cos(math.pi * progress)
            wxb = wxb_scale * wxb

        self.total_training_steps += 1
        return self.scale[None, :, None] * x + wxb

class RandAdd(nn.Module):
    def __init__(
        self,
        n_channels: int = 0,
        p: float = 0.0, # probability of no noise
        std: float = 1.0,
        sample_std: bool = False,
    ):
        super().__init__()
        self.p = p
        self.scale = nn.Parameter(torch.ones(n_channels))
        self.std = std
        self.sample_std = sample_std

        self.kernel_size = 1 # for TDS compatibility
        self.stride = 1 # for TDS compatibility
        return  # noqa: PLR1711
    
    def forward(self, x: torch.Tensor):
        B, C, T = x.shape  # noqa: RUF059
        if not self.training:
            return self.scale[None, :, None] * x
        if self.sample_std:
            # Uniform from 0 to std
            std = self.std * torch.rand((B, 1, 1), device=x.device)
        else:
            std = self.std
        noise = std * torch.randn_like(x)
        mask = (torch.rand((B,), device=x.device) >= self.p) # If True: keep noise.
        noise = mask[:, None, None] * noise
        return self.scale[None, :, None] * x + noise
