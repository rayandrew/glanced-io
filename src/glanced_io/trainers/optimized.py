import contextlib
from itertools import islice

import torch
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from glanced_io.config import TrainConfig
from glanced_io.core import dist
from glanced_io.core.progress import Progress
from glanced_io.core.tracing import ai
from glanced_io.data.dataset import OptimizedDataset
from glanced_io.data.loader import create_loader
from glanced_io.trainers.common import (
    create_optimizer,
    create_scheduler,
    latitude_weights,
    variable_weights,
    weighted_mean,
)

AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "16": torch.float16, "32": None}


class Stepper:
    """Forward, backward and optimizer step for one batch, with gradient accumulation."""

    def __init__(self, model: nn.Module, config: TrainConfig, latitude, steps_per_epoch: int):
        self.device = dist.device(config.device)
        self.accumulate = config.accumulate_grad_batches
        self.dtype = AUTOCAST_DTYPES[config.precision]
        self.model = DistributedDataParallel(
            nn.SyncBatchNorm.convert_sync_batchnorm(model).to(self.device),
            device_ids=[self.device] if config.device == "cuda" else None,
        )
        self.model.register_comm_hook(state=None, hook=fp16_compress_hook)
        self.weights = latitude_weights(latitude, self.device), variable_weights(self.device)
        self.optimizer = create_optimizer(self.model, config)
        self.scheduler = create_scheduler(self.optimizer, config, steps_per_epoch)
        self.scaler = torch.amp.GradScaler(config.device, enabled=config.precision == "16")

    @ai.device.transfer
    def to_device(self, batch: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return tuple(tensor.to(self.device) for tensor in batch)

    @ai.compute.forward
    def forward(self, inputs: torch.Tensor, difference: torch.Tensor, interval: torch.Tensor):
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype is not None):
            error = nn.functional.mse_loss(self.model(inputs, interval), difference, reduction="none")
            return weighted_mean(error, *self.weights)

    @ai.compute.backward
    def backward(self, loss: torch.Tensor, update: bool) -> None:
        self.scaler.scale(loss / self.accumulate).backward()
        if update:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

    @ai.compute
    def step(self, batch: tuple[torch.Tensor, ...], number: int, last: bool) -> None:
        """Train on one batch. ``number`` counts from 1 in each epoch."""
        if (number - 1) % self.accumulate == 0:
            self.optimizer.zero_grad(set_to_none=True)
        update = last or number % self.accumulate == 0
        with contextlib.nullcontext() if update else self.model.no_sync():
            self.backward(self.forward(*batch), update)


@ai.pipeline.train
def train(model: nn.Module, config: TrainConfig, progress: Progress) -> None:
    """Train with a plain PyTorch loop."""
    dataset = OptimizedDataset(config)
    sampler = DistributedSampler(dataset, dist.size(), dist.rank(), seed=config.seed)
    loader = create_loader(dataset, config, batch_size=None, sampler=sampler, persistent_workers=True)
    stepper = Stepper(model, config, dataset.normalization.latitude, len(sampler))
    steps = min(len(loader), config.max_steps) if config.max_steps > 0 else len(loader)

    for epoch in ai.pipeline.epoch.iter(range(1, config.epochs + 1), include_iter=False):
        sampler.set_epoch(epoch)
        progress.start_epoch(steps)
        batches = ai.dataloader.fetch.iter(islice(loader, steps), include_block=True)
        for number, batch in enumerate(batches, start=1):
            ai.update(epoch=epoch, step=number)
            stepper.step(stepper.to_device(batch), number, last=number == steps)
            progress.step()
        progress.end_epoch()
