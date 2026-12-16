import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def build_linear_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int = 10,
    max_epochs: int = 200,
    start_lr: float = 1.5e-6,
    peak_lr: float = 1.5e-3,
    end_lr: float = 5e-6,
) -> SequentialLR:
    """Linear warmup to peak_lr, then cosine decay to end_lr."""

    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be non-negative")
    if max_epochs <= 0:
        raise ValueError("max_epochs must be positive")
    if peak_lr <= 0:
        raise ValueError("peak_lr must be positive")

    # Ensure the optimizer starts at the intended peak LR so factors are consistent.
    for group in optimizer.param_groups:
        group["lr"] = peak_lr

    cosine_steps = max(max_epochs - warmup_epochs, 1)
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cosine_steps,
        eta_min=end_lr,
    )

    if warmup_epochs == 0:
        return cosine_scheduler

    start_factor = start_lr / peak_lr
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )

    return SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )
