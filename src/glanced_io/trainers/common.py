import math

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from glanced_io.config import TrainConfig
from glanced_io.data.era5 import LOSS_WEIGHTS


def latitude_weights(latitude: np.ndarray, device: torch.device | str) -> torch.Tensor:
    weights = torch.cos(torch.deg2rad(torch.as_tensor(latitude, device=device, dtype=torch.float32)))
    return (weights / weights.mean()).view(1, 1, -1, 1)


def variable_weights(device: torch.device | str) -> torch.Tensor:
    weights = torch.tensor(list(LOSS_WEIGHTS.values()), device=device, dtype=torch.float32)
    return (weights / weights.sum()).view(1, -1, 1, 1)


def weighted_mean(error: torch.Tensor, latitude: torch.Tensor, variable: torch.Tensor) -> torch.Tensor:
    """Average a (batch, variable, latitude, longitude) error with both weights."""
    return (error * latitude * variable).sum(dim=1).mean()


def create_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        embedding = "channel_embed" in name or "pos_embed" in name
        (no_decay if embedding else decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.lr,
        betas=tuple(config.betas),
        weight_decay=config.weight_decay,
    )


def create_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig, steps_per_epoch: int) -> LambdaLR:
    """Linear warmup, then cosine decay to ``eta_min``."""
    updates_per_epoch = math.ceil(steps_per_epoch / config.accumulate_grad_batches)
    warmup = config.warmup_epochs * updates_per_epoch
    total = config.epochs * updates_per_epoch

    def learning_rate(step: int) -> float:
        if step < warmup:
            progress = step / max(1, warmup - 1)
            return config.warmup_start_lr + progress * (config.lr - config.warmup_start_lr)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return config.eta_min + (config.lr - config.eta_min) * (1 + math.cos(math.pi * progress)) / 2

    return LambdaLR(optimizer, lambda step: learning_rate(step) / config.lr)
