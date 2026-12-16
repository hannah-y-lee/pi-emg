
import os
from collections.abc import Sequence
from configparser import RawConfigParser

import torch
from torch import nn

from emg2pose.mapping import SampleMap, UserMap
from emg2pose.user_ids import DEFAULT_USER_IDX

DEFAULT_IDX_AT_TEST_TIME = RawConfigParser.BOOLEAN_STATES[os.getenv("DEFAULT_IDX_AT_TEST_TIME", "True").lower()]

class BaseTramHead(nn.Module):
    def __init__(self):
        super().__init__()
        return  # noqa: PLR1711
    def forward(self, x: torch.Tensor, **kwargs):
        return x

class StandardTramHead(nn.Module):
    def __init__(
        self,
        max_users: int | None = 317,
        user_embedding_dim: int = 64,
        split_side: bool = True,
        max_samples: int | None = None,
        sample_embedding_dim: int = 64,
        input_dim: int = 64,
        hidden_dims: Sequence[int] = (512,),
        p: float | None = None,
    ):
        super().__init__()
        if max_users is not None:
            self.user_embedding = nn.Embedding(max_users, user_embedding_dim)
            self.user_embedding_dim = user_embedding_dim
        else:
            self.user_embedding = None
            self.user_embedding_dim = 0
        self.split_side = split_side
        
        if max_samples is not None:
            self.sample_embedding = nn.Embedding(max_samples, sample_embedding_dim)
            self.sample_embedding_dim = sample_embedding_dim
        else:
            self.sample_embedding = None
            self.sample_embedding_dim = 0

        mlp_layers = []
        last_dim = input_dim + self.user_embedding_dim + self.sample_embedding_dim
        for hidden_dim in hidden_dims:
            mlp_layers.append(nn.Linear(last_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            last_dim = hidden_dim
        mlp_layers.append(nn.Linear(last_dim, input_dim))
        self.mlp = nn.Sequential(*mlp_layers)

        self._p = p # Set to float if you want to use this in a McLayer fashion instead.
        return  # noqa: PLR1711
    
    def forward(
        self,
        x: torch.Tensor,
        user_idx: torch.Tensor | None = None,
        sample_idx: torch.Tensor | None = None,
        side: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        B, C, T = x.shape  # noqa: RUF059
        device = x.device
        if user_idx is not None and self.split_side and side is not None:
            user_idx = torch.where(
                user_idx == DEFAULT_USER_IDX,
                user_idx,
                2*user_idx - 1 + side, # there are two sides. non-default users start at index 1.
            )
        if (self.training) and (user_idx is not None) and (self._p is not None):
            # Randomly use default map instead with probability p (training only).
            sample = torch.rand(B, device=device)
            default_tensor = torch.full_like(user_idx, DEFAULT_USER_IDX)
            user_idx = torch.where(sample >= self._p, user_idx, default_tensor)
        if user_idx is None or (DEFAULT_IDX_AT_TEST_TIME and not self.training):
            # Use default if user_idx is not provided,
            #   or if DEFAULT_IDX_AT_TEST_TIME is True during validation/testing.
            #   (default True)
            user_idx = torch.full((B,), DEFAULT_USER_IDX, dtype=torch.int32, device=device)

        if self.user_embedding is not None:
            user_embed: torch.Tensor = self.user_embedding(user_idx)
            x = torch.cat([x, user_embed[:, :, None].repeat(1, 1, T)], dim=1)
        if self.sample_embedding is not None:
            sample_embed: torch.Tensor = self.sample_embedding(sample_idx)
            x = torch.cat([x, sample_embed[:, :, None].repeat(1, 1, T)], dim=1)

        x = x.permute(0, 2, 1)
        x = self.mlp(x)
        x = x.permute(0, 2, 1)
        return x

class McLayerTramHead(nn.Module):
    def __init__(
        self,
        user_mclayer: UserMap | None = None,
        sample_mclayer: SampleMap | None = None,
    ):
        """
        For non-probabilistic conditioning (always use conditioning info),
            set the p of the respective McLayer to 0.0.
            i.e. zero probability of using generic parameters.
        """
        super().__init__()
        self.user_mclayer = user_mclayer
        self.sample_mclayer = sample_mclayer
        return  # noqa: PLR1711

    def forward(
        self,
        x: torch.Tensor,
        user_idx: torch.Tensor | None = None,
        sample_idx: torch.Tensor | None = None,
        side: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if self.user_mclayer is not None:
            x = self.user_mclayer.forward(x, user_idx=user_idx, side=side)
        if self.sample_mclayer is not None:
            x = self.sample_mclayer.forward(x, sample_idx=sample_idx, side=None)
        return x
