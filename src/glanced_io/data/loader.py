from torch.utils.data import DataLoader

from glanced_io.config import TrainConfig
from glanced_io.core.tracing import ai
from glanced_io.data.dataset import ERA5Dataset


@ai.dataloader.init
def create_loader(dataset: ERA5Dataset, config: TrainConfig, **options) -> DataLoader:
    if config.num_workers:
        options |= {"prefetch_factor": config.prefetch_factor, "worker_init_fn": dataset.worker_init}
    else:
        options.pop("persistent_workers", None)
    return DataLoader(dataset, num_workers=config.num_workers, **options)
