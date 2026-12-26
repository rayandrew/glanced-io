"""Lightning with DFTracer events around each epoch, fetch, transfer and compute step."""

import lightning.pytorch as pl
from lightning.pytorch.loops.fit_loop import _FitLoop
from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop
from lightning.pytorch.strategies import DDPStrategy

from glanced_io.core.tracing import ai

fetch_block = ai.dataloader.fetch.derive("block")


class _TracedFetcher:
    def __init__(self, fetcher):
        self._fetcher = fetcher

    def __getattr__(self, name: str):
        return getattr(self._fetcher, name)

    def __next__(self):
        with ai.dataloader.fetch:
            batch = next(self._fetcher)
        fetch_block.start()
        return batch


class _TracedEpochLoop(_TrainingEpochLoop):
    def __init__(self, trainer: pl.Trainer):
        super().__init__(trainer)
        self.automatic_optimization.run = ai.compute(self.automatic_optimization.run)

    def advance(self, data_fetcher) -> None:
        super().advance(_TracedFetcher(data_fetcher))
        fetch_block.stop()


class _TracedFitLoop(_FitLoop):
    def on_advance_start(self) -> None:
        ai.pipeline.epoch.start()
        super().on_advance_start()

    def on_advance_end(self) -> None:
        super().on_advance_end()
        ai.update(epoch=self.trainer.current_epoch)
        ai.pipeline.epoch.stop()


class TracedDDPStrategy(DDPStrategy):
    @ai.device.transfer
    def batch_to_device(self, *args, **kwargs):
        return super().batch_to_device(*args, **kwargs)


class TracedTrainer(pl.Trainer):
    def __init__(self, max_epochs: int, **options):
        super().__init__(max_epochs=max_epochs, **options)
        self.fit_loop = _TracedFitLoop(self, max_epochs=max_epochs)
        self.fit_loop.epoch_loop = _TracedEpochLoop(self)

    @ai.pipeline.train
    def fit(self, *args, **kwargs):
        return super().fit(*args, **kwargs)
