import lightning.pytorch as pl
import torch
from lightning.pytorch.plugins.environments import MPIEnvironment
from torch import nn

from glanced_io.config import TrainConfig
from glanced_io.core import dist
from glanced_io.core.progress import Progress
from glanced_io.core.tracing import ai
from glanced_io.data.dataset import OriginalDataset
from glanced_io.data.loader import create_loader
from glanced_io.trainers.common import (
    create_optimizer,
    create_scheduler,
    latitude_weights,
    variable_weights,
    weighted_mean,
)
from glanced_io.trainers.lightning_tracing import TracedDDPStrategy, TracedTrainer


class WeatherModule(pl.LightningModule):
    def __init__(self, model: nn.Module, config: TrainConfig, dataset: OriginalDataset):
        super().__init__()
        self.model = model
        self.config = config
        self.latitude = dataset.normalization.latitude
        self.steps_per_epoch = max(1, len(dataset) // dist.size())

    @ai.compute.forward
    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        inputs, difference, _, _, interval, names = batch
        error = (self.model(inputs, interval[:, 0]) - difference[:, 0]) ** 2
        # The original code builds the weights and one loss per variable in every step.
        latitude = latitude_weights(self.latitude, error.device)
        losses = {f"w_mse_{name}": (error[:, index] * latitude[0]).mean() for index, name in enumerate(names)}
        losses["loss"] = weighted_mean(error, latitude, variable_weights(error.device))
        self.log("loss", losses["loss"], prog_bar=True, batch_size=len(inputs))
        return losses["loss"]

    @ai.compute.backward
    def backward(self, loss: torch.Tensor, *args, **kwargs) -> None:
        super().backward(loss, *args, **kwargs)

    def configure_optimizers(self) -> dict:
        optimizer = create_optimizer(self, self.config)
        scheduler = create_scheduler(optimizer, self.config, self.steps_per_epoch)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


class ProgressCallback(pl.Callback):
    def __init__(self, progress: Progress):
        self.progress = progress

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.progress.start_epoch(trainer.num_training_batches)

    def on_train_batch_end(self, *args, **kwargs) -> None:
        self.progress.step()

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.progress.end_epoch()


def train(model: nn.Module, config: TrainConfig, progress: Progress) -> None:
    """Train with PyTorch Lightning, as the original code does."""
    dataset = OriginalDataset(config)
    loader = create_loader(dataset, config, batch_size=1, shuffle=True, collate_fn=OriginalDataset.collate)
    trainer = TracedTrainer(
        max_epochs=config.epochs,
        num_nodes=dist.num_nodes(),
        accelerator=config.device,
        precision=config.precision,
        strategy=TracedDDPStrategy(parallel_devices=dist.devices(config.device)),
        plugins=[MPIEnvironment()],
        callbacks=[ProgressCallback(progress)],
        limit_train_batches=config.max_steps if config.max_steps > 0 else None,
        accumulate_grad_batches=config.accumulate_grad_batches,
        sync_batchnorm=config.device == "cuda",
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=config.output_dir,
    )
    trainer.fit(WeatherModule(model, config, dataset), loader)
