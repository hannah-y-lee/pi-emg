
import os
from configparser import RawConfigParser

import torch
from torch import nn

from emg2pose.user_ids import DEFAULT_USER_IDX

DEFAULT_IDX_AT_TEST_TIME = RawConfigParser.BOOLEAN_STATES[os.getenv("DEFAULT_IDX_AT_TEST_TIME", "True").lower()]

class UserMap(nn.Module):
    def __init__(
        self,
        n_channels: int = 16,
        max_users: int = 1,
        split_side: bool = False,
        diag: bool = False,
        learn_default: bool = True,
        p: float = 0.0,
        shuffle_user_idx: bool = False,
    ):
        """
        p: probability of using default mapping.
        """
        super().__init__()

        self._p = p # probability of using the default.
        self.split_side = split_side
        self.diag = diag
        if self.diag:
            self.mapping_ws = nn.Parameter(torch.ones((max_users, n_channels)))
        else:
            self.mapping_ws = nn.Parameter(torch.stack([torch.eye(n_channels) for _ in range(max_users)], dim=0).contiguous().detach().clone())
        self.mapping_bs = nn.Parameter(torch.zeros((max_users, n_channels)))
        self.learn_default = learn_default
        self.shuffle_user_idx = shuffle_user_idx

        self.kernel_size = 1 # for TDS compatibility
        self.stride = 1 # for TDS compatibility
    
    def forward(
        self,
        x: torch.Tensor,
        user_idx: torch.Tensor | None,
        side: torch.Tensor | None = None
    ):
        """
        emg: BCT
        """
        B = x.shape[0]
        x_in = x
        device = x.device
        if user_idx is not None and self.split_side and side is not None:
            user_idx = torch.where(
                user_idx == DEFAULT_USER_IDX,
                user_idx,
                2*user_idx - 1 + side, # there are two sides. non-default users start at index 1.
            )
        if self.training and user_idx is not None:
            # Randomly use default map instead with probability p.
            sample = torch.rand(B, device=device)
            default_tensor = torch.full_like(user_idx, DEFAULT_USER_IDX)
            users_idx = torch.where(sample >= self._p, user_idx, default_tensor)
        else:
            # Use default always during validation and testing
            if DEFAULT_IDX_AT_TEST_TIME or user_idx is None:
                users_idx = torch.full((B,), DEFAULT_USER_IDX, dtype=torch.int32, device=device)
            else:
                users_idx = user_idx

        if self.training and self.shuffle_user_idx:
            users_idx = users_idx[torch.randperm(len(users_idx))]
        
        weights = self.mapping_ws[users_idx]
        biases = self.mapping_bs[users_idx] # shape (B, C)
        if self.diag:
            x = weights[:, :, None]*x # bc1 x bct -> bct
        else:
            x = weights@x # bcc x bct -> bct
        x = x + biases[:, :, None]

        if not self.learn_default:
            user_mask = (users_idx == DEFAULT_USER_IDX)
            x = torch.where(
                torch.broadcast_to(user_mask[:, None, None], x.shape),
                x_in, # Identity map for DEFAULT_USER_IDX
                x,
            )
        return x

class SessionMap(UserMap):
    def forward(
        self,
        x: torch.Tensor,
        session_idx: torch.Tensor | None,
        side: torch.Tensor | None = None
    ):
        if not self.training: # session idx should never be known at validation and test-time.
            session_idx = None
        return super().forward(
            x,
            session_idx,
            side,
        )

class SampleMap(UserMap):
    def forward(
        self,
        x: torch.Tensor,
        sample_idx: torch.Tensor | None,
        side: torch.Tensor | None = None
    ):
        if not self.training: # sample idx should never be known at validation and test-time.
            sample_idx = None
        return super().forward(
            x,
            sample_idx,
            side,
        )
