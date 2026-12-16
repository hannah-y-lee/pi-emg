
import torch
from torch import nn
from torch.nn import functional as F


class CumMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
        )
    def forward(self, x: torch.Tensor):
        # x: BTC, i.e. NLH
        assert x.ndim == 3
        h = self.mlp(x)
        h_sum = torch.cumsum(h, dim=1)
        h_mean = h_sum / (torch.arange(1, 1 + h.shape[1], dtype=h.dtype, device=h.device)[None, :, None])
        return h_mean, None # Return a tuple for GRU-like behavior.

class CTFiLM(nn.Module):
    def __init__(
        self,
        pool_width: int = 1,
        in_features: int = 1,
        hidden_features: int = 1,
        rnn_type: str = 'gru',
    ):
        """Causal version of Temporal FiLM (Birnbaum 2019, Perez 2017)"""
        super().__init__()
        self.pool_width = pool_width
        self.deterministic = False

        if rnn_type == 'gru':
            self.rnn = nn.GRU(in_features, hidden_features, batch_first=True)
        elif rnn_type == 'cum_mlp':
            self.rnn = CumMLP(in_features, hidden_features)

        self.mlp_gamma = nn.Sequential(
            nn.Linear(hidden_features, in_features),
            nn.Sigmoid(),
        )
        self.mlp_beta = nn.Linear(hidden_features, in_features)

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
        gamma_down: torch.Tensor = self.mlp_gamma(rnn_h_down) # NLH
        beta_down: torch.Tensor = self.mlp_beta(rnn_h_down) # NLH
        gamma_down = gamma_down.permute((0, 2, 1)) # BTC -> BCT, i.e. NHL
        beta_down = beta_down.permute((0, 2, 1)) # BTC -> BCT, i.e. NHL

        gamma = gamma_down.repeat_interleave(self.pool_width, dim=-1)[:, :, 0:T]
        beta = beta_down.repeat_interleave(self.pool_width, dim=-1)[:, :, 0:T]
        out = gamma*x_in + beta
        return out
