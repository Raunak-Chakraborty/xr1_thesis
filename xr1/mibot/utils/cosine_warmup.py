# Copyright (C) 2026 Xiaomi Corporation.
import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    max_lr: float = 4e-4,
    warmup_lr_start: float = 1e-6,
    min_lr: float = 8e-5,
    last_epoch: int = -1,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        warmup_lr_start_ = warmup_lr_start
        if current_step < num_warmup_steps:
            if warmup_lr_start_ < 0:
                warmup_lr_start_ = max_lr
            lr = min(
                max_lr,
                warmup_lr_start_ + (max_lr - warmup_lr_start_) * current_step / max(num_warmup_steps, 1),
            )
            return lr
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        lr = (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)) + min_lr
        return lr

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def cosine_factor(step, warmup, total, floor=0.25):
    """Relative multiplier, preserving different Muon/AdamW base LRs."""
    if not (0 < warmup < total and 0 < floor <= 1):
        raise ValueError('Bad LR schedule configuration')

    if step < warmup:
        return 0.1 + 0.9 * max(0, step) / warmup

    progress = min(
        1.0,
        max(0.0, (step - warmup) / (total - warmup))
    )

    return floor + (
        (1.0 - floor)
        * 0.5
        * (1 + math.cos(math.pi * progress))
    )
