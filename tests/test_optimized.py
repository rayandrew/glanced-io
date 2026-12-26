from itertools import pairwise

import numpy as np
import pytest
import torch
from torch import nn

from glanced_io.config import load_run
from glanced_io.trainers import optimized
from glanced_io.trainers.common import create_scheduler


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, inputs, interval):
        return self.weight * inputs


@pytest.fixture
def process_group(tmp_path):
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/init", rank=0, world_size=1)
    yield
    torch.distributed.destroy_process_group()


def test_the_last_batches_of_an_epoch_also_update_the_model(process_group, tmp_path):
    config = load_run(
        "tst-lg", "optimized", "local", overrides={"accumulate_grad_batches": 2, "warmup_epochs": 0}
    )
    stepper = optimized.Stepper(Scale(), config.train_config(tmp_path), np.zeros(4), steps_per_epoch=5)
    batch = torch.ones(1, 69, 4, 8), torch.zeros(1, 69, 4, 8), torch.ones(1)
    weights = [1.0]
    for number in range(1, 6):
        stepper.step(batch, number, last=number == 5)
        weights.append(stepper.model.module.weight.item())
    changed = [after != before for before, after in pairwise(weights)]
    assert changed == [False, True, False, True, True]


def test_warmup_counts_model_updates_and_not_batches(tmp_path):
    overrides = {"accumulate_grad_batches": 2, "warmup_epochs": 1, "epochs": 3, "lr": 0.5}
    config = load_run("tst-lg", "optimized", "local", overrides=overrides).train_config(tmp_path)
    optimizer = torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=config.lr)
    scheduler = create_scheduler(optimizer, config, steps_per_epoch=5)
    rates = []
    for _ in range(4):
        rates.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([1e-8, 0.25, 0.5, 0.5])
