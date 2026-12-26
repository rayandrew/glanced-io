"""Entry point of each training rank: ``python -m glanced_io.train <config.json>``."""

import random
import sys
from pathlib import Path

import numpy as np
import torch

from glanced_io.config import TrainConfig
from glanced_io.core import dist, log, tracing
from glanced_io.core.progress import Progress
from glanced_io.data.era5 import GRIDS, TRAINING_VARIABLES
from glanced_io.models import create_model
from glanced_io.trainers import TRAINERS


def main() -> None:
    config = TrainConfig.load(sys.argv[1])
    output_dir = Path(config.output_dir)
    log.configure(output_dir)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    dist.init_process_group(config.device, config.hostname_suffix)

    tracer = tracing.start(output_dir, Path(config.data_dir), dist.rank(), dist.size())
    with tracing.ai:
        model = create_model(
            image_size=GRIDS[config.size].shape, channels=len(TRAINING_VARIABLES), **config.model
        )
        progress = Progress(config.epochs, output_dir)
        TRAINERS[config.pipeline](model, config, progress)
    tracer.finalize()

    dist.world().barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
