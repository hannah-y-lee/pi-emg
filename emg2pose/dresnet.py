
import inspect
import math
import os
from collections.abc import Sequence
from configparser import RawConfigParser

import torch
from torch import nn
from torch.func import functional_call, vmap

from emg2pose.grl import GradientReversalLayer, grad_reverse
from emg2pose.networks import TdsNetwork, TdsStage
from emg2pose.user_ids import DEFAULT_USER_IDX

DEFAULT_IDX_AT_TEST_TIME = RawConfigParser.BOOLEAN_STATES[os.getenv("DEFAULT_IDX_AT_TEST_TIME", "True").lower()]

class DirectLoopDResWrapper(nn.Module):
    """
    Simpler, loop-based wrapper using functional_call.
    Zero changes required to underlying Conv1dBlock or TdsStage architectures.
    """
    def __init__(
        self,
        base_module: nn.Module,
        max_users: int = 317,
        split_side: bool = True,
    ):
        super().__init__()
        self.base_module = base_module
        
        # 1. Store shared base parameters
        base_params = dict(base_module.named_parameters())
        
        # 2. Domain offset dictionary: [num_domains, *param_shape]
        self.domain_deltas = nn.ParameterDict({
            name.replace('.', '_'): nn.Parameter(
                torch.zeros(max_users, *param.shape)
            )
            for name, param in base_params.items()
            if param.dim() >= 2 and "weight" in name  # Breakpoint selection
        })

        self.split_side = split_side

    def forward(
        self, 
        x: torch.Tensor,
        user_idx: torch.Tensor | None,
        side: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = x.shape[0]
        device = x.device

        # TODO: fix this!!
        if user_idx is not None and self.split_side and side is not None:
            user_idx = torch.where(
                user_idx == DEFAULT_USER_IDX,
                user_idx,
                2*user_idx - 1 + side, # there are two sides. non-default users start at index 1.
            )
        if not self.training and (DEFAULT_IDX_AT_TEST_TIME or user_idx is None):
            users_idx = torch.full((B,), DEFAULT_USER_IDX, dtype=torch.int32, device=device)
        else:
            users_idx = user_idx
        domain_ids = users_idx
        
        base_params = dict(self.base_module.named_parameters())
        
        # Iterate over unique domains present in the batch
        unique_domains = torch.unique(domain_ids)

        out = None
        for d_id in unique_domains:
            d_idx = d_id.item()
            mask = (domain_ids == d_id)
            
            # Construct fused parameter set for domain `d_idx`
            effective_params = {}
            for name, param in base_params.items():
                sanitized_name = name.replace('.', '_')
                if sanitized_name in self.domain_deltas:
                    # W_eff = W_shared + Delta_W_d
                    effective_params[name] = param + self.domain_deltas[sanitized_name][d_idx]
                else:
                    effective_params[name] = param
            
            # Execute base module on the slice of inputs for this domain
            sub_out = functional_call(self.base_module, effective_params, (x[mask],))

            if out is None:
                out_shape = (x.shape[0], *sub_out.shape[1:])
                out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
            out[mask] = sub_out
        assert out is not None
        return out

    def __getattr__(self, name: str):
            """
            Fallback attribute getter:
            If `name` isn't found in `self` (or nn.Module's internal dicts),
            forward the attribute lookup directly to `self.base_module`.
            """
            try:
                return super().__getattr__(name)
            except AttributeError:
                print(f'{name = }')
                # Prevent infinite recursion during initialization before base_module is set
                if hasattr(self, "base_module"):
                    return getattr(self.base_module, name)
                raise



class FastDResWrapper(nn.Module):
    """
    Vectorized DResNet wrapper using vmap + functional_call.
    Replaces the Python loop while maintaining exact compatibility with user/side indexing rules.
    """
    def __init__(
        self,
        base_module: nn.Module,
        max_users: int = 317,
        split_side: bool = True,
    ):
        super().__init__()
        self.base_module = base_module
        self.split_side = split_side

        # Extract base module parameters
        base_params = dict(base_module.named_parameters())

        # Domain residual offset dictionary: [max_users, *param_shape]
        self.domain_deltas = nn.ParameterDict({
            name.replace('.', '_'): nn.Parameter(
                torch.zeros(max_users, *param.shape)
            )
            for name, param in base_params.items()
            if param.dim() >= 2 and "weight" in name  # Breakpoint selection
        })

    def forward(
        self,
        x: torch.Tensor,
        user_idx: torch.Tensor | None = None,
        side: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        B = x.shape[0]
        device = x.device

        # 1. Domain Indexing & Side-Splitting Logic
        if user_idx is not None and self.split_side and side is not None:
            user_idx = torch.where(
                user_idx == DEFAULT_USER_IDX,
                user_idx,
                2 * user_idx - 1 + side,  # Two sides; non-default users start at index 1
            )

        if not self.training and (DEFAULT_IDX_AT_TEST_TIME or user_idx is None):
            domain_ids = torch.full((B,), DEFAULT_USER_IDX, dtype=torch.long, device=device)
        else:
            assert user_idx is not None, "user_idx cannot be None during training unless default idx is used."
            domain_ids = user_idx.long()

        # 2. Build Batched Parameter Dictionary: [B, *param_shape]
        base_params = dict(self.base_module.named_parameters())
        sample_params = {}

        for name, param in base_params.items():
            sanitized_name = name.replace('.', '_')
            if sanitized_name in self.domain_deltas:
                # Gather per-sample deltas: [B, *param.shape]
                deltas = self.domain_deltas[sanitized_name][domain_ids]
                sample_params[name] = param.unsqueeze(0) + deltas
            else:
                # Expand shared parameter along batch dimension: [B, *param.shape]
                sample_params[name] = param.unsqueeze(0).expand(B, *param.shape)

        # 3. Single-Sample Forward Helper for vmap
        def single_sample_forward(params, single_x):
            # Evaluates 1 sample of shape [C, T, ...] -> returns [C_out, T_out, ...]
            res = functional_call(self.base_module, params, (single_x.unsqueeze(0), *args), kwargs)
            # Handle tuple output if base_module returns multiple outputs
            if isinstance(res, tuple):
                return tuple(item.squeeze(0) for item in res)
            return res.squeeze(0)

        # 4. Single-Pass Vectorized Batch Evaluation via vmap
        return vmap(single_sample_forward)(sample_params, x)

    def __getattr__(self, name: str):
            """
            Fallback attribute getter:
            If `name` isn't found in `self` (or nn.Module's internal dicts),
            forward the attribute lookup directly to `self.base_module`.
            """
            try:
                return super().__getattr__(name)
            except AttributeError:
                print(f'{name = }')
                # Prevent infinite recursion during initialization before base_module is set
                if hasattr(self, "base_module"):
                    return getattr(self.base_module, name)
                raise

class DomainTdsNetworkWrapper(TdsNetwork):
    def __init__(
        self,
        conv_blocks: Sequence[nn.Module],
        tds_stages: Sequence[TdsStage],
        max_users: int = 317,
        split_side: bool = True,
    ):
        """
        Subclass in order that we don't have to modify pose_module behavior.
        """
        # dummy instantiation, purely for interface compatibility.
        # This shouldn't require extra parameters since the modules themselves are reused.
        super().__init__( 
            conv_blocks=conv_blocks,
            tds_stages=tds_stages,
        )

        self.base_module = TdsNetwork(conv_blocks=conv_blocks, tds_stages=tds_stages)
        self.dresnet_wrapper = FastDResWrapper(
            base_module=self.base_module,
            max_users=max_users,
            split_side=split_side,
        )

        return  # noqa: PLR1711

    def forward(self, x, **kwargs):
        return self.dresnet_wrapper.forward(x, **kwargs)

    
class DomainClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 64,
        output_dim: int = 317,
        hidden_dims: Sequence[int] = (256,),
        constant_alpha: bool = True,
        total_training_steps: int = 1,
    ):
        super().__init__()

        last = input_dim
        mlp_layers = []
        for hidden_dim in hidden_dims:
            mlp_layers.append(nn.Linear(last, hidden_dim))
            mlp_layers.append(nn.ReLU())
            last = hidden_dim
        mlp_layers.append(nn.Linear(last, output_dim))
        self.mlp = nn.Sequential(*mlp_layers)

        self.constant_alpha = constant_alpha
        self.n_training_steps = 0
        self.total_training_steps = total_training_steps
        return  # noqa: PLR1711
    
    def forward(
        self,
        features: torch.Tensor,
    ):
        B, C, T = features.shape  # noqa: RUF059
        # Apply gradient reversal such that any backpropagated gradients are inverted.
        if self.constant_alpha:
            alpha = 1.0
        else:
            # This follows the schedule for \lambda_p propoed by Ganin et al., 2016
            relative_progress = min(self.n_training_steps / self.total_training_steps, 1.0)
            gamma = 10
            alpha = -1 + (2 / (1 + math.exp(-gamma * relative_progress)))
        features = grad_reverse(features, alpha)

        features = features.permute(0, 2, 1) # BTC
        domain_preds: torch.Tensor = self.mlp(features) # BTD
        domain_preds = domain_preds.mean(1) # BD


        if self.training:
            self.n_training_steps += 1
        return domain_preds
