
import torch
from torch import nn
from torch.nn import functional as F


class ResGRU(nn.Module):
    def __init__(
        self,
        pool_width: int = 1,
        in_features: int = 1,
        hidden_features: int = 1,
    ):
        super().__init__()
        self.pool_width = pool_width
        self.deterministic = False

        self.rnn = nn.GRU(in_features, hidden_features, batch_first=True)
        self.linear = nn.Linear(hidden_features, in_features)

        self.kernel_size = 1 # for TDS compatibility
        self.stride = 1 # for TDS compatibility
    
    def __call__(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        B, C, T = x.shape  # noqa: RUF059
        x_in = x

        pad_r = 0
        pad_l = (self.pool_width - 1) # pad left for causality
        x = F.pad(x, (pad_l, pad_r), mode='replicate')
        x_down = torch.avg_pool1d(x, self.pool_width, stride=self.pool_width)

        x_down = x_down.permute((0, 2, 1)) # BCT -> BTC, i.e. NLH
        rnn_h_down: torch.Tensor = self.rnn(x_down)[0] # NLH
        lin_h_down: torch.Tensor = self.linear(rnn_h_down)
        lin_h_down = lin_h_down.permute((0, 2, 1)) # BTC -> BCT, i.e. NHL
        lin_h = lin_h_down.repeat_interleave(self.pool_width, dim=-1)[:, :, 0:T]

        out = lin_h + x_in
        return out
