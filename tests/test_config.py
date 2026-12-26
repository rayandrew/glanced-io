import json
from pathlib import Path

import pytest

from glanced_io.config import ConfigError, load_run
from glanced_io.data.era5 import GRIDS
from glanced_io.proxy.config import workload as proxy_workload

PAPER_RUNS = json.loads((Path(__file__).parent / "fixtures" / "paper-commands.json").read_text())
MODEL_FLAGS = {
    "sfno": {"embed-dim": int, "num-layers": int, "scale-factor": int},
    "stormer": {"hidden-size": int, "patch-size": int, "depth": int, "num-heads": int, "mlp-ratio": float},
}


@pytest.mark.parametrize("paper", PAPER_RUNS, ids=lambda run: f"{run['workload']}-{run['version']}")
def test_settings_match_the_paper_run(paper):
    run = load_run(paper["workload"], paper["version"], "tuolumne")
    config = run.train_config(Path("out"))
    flags = paper["flags"]
    model = MODEL_FLAGS[flags["model"]]

    def numbers(name, kind=int):
        return [kind(value) for value in flags.get(name, "").split()]

    assert (run.nodes, run.nodes * run.site.ranks_per_node) == (paper["nodes"], paper["ranks"])
    assert (config.pipeline, config.layout) == (flags["dataset-version"], flags["dataset"])
    assert list(GRIDS[config.size].shape) == numbers("in-img-size")
    assert config.model == {
        "name": flags["model"],
        **{name.replace("-", "_"): kind(flags[name]) for name, kind in model.items()},
    }
    # The old code used 8 workers when the command had no --num-workers.
    assert config.num_workers == int(flags.get("num-workers", 8))
    assert config.prefetch_factor == int(flags["prefetch-factor"])
    assert config.accumulate_grad_batches == int(flags.get("accumulate-grad-batches", 1))
    assert (config.epochs, config.max_steps) == (int(flags["epochs"]), int(flags["max-steps"]))
    assert config.intervals == numbers("intervals")
    assert config.years == numbers("year-list")
    assert config.betas == [float(flags["beta-1"]), float(flags["beta-2"])]
    assert config.warmup_epochs == int(flags["warmup-epochs"])
    for name in ("lr", "weight_decay", "warmup_start_lr", "eta_min"):
        assert getattr(config, name) == float(flags[name.replace("_", "-")])
    assert config.precision == flags["precision"]


def test_each_size_has_its_own_data_folder():
    run = load_run("sfno-sm", "optimized", "local", overrides={"size": "lg"})
    assert run.data_dir.name == "era5-lg"
    tuned = {size: load_run("sfno-lg", "tuned", "local", overrides={"size": size}) for size in ("lg", "sm")}
    assert tuned["lg"].data_dir != tuned["sm"].data_dir


def test_proxy_refuses_intervals_that_it_cannot_read():
    run = load_run("sfno-sm", "tuned", "local", overrides={"intervals": [6]})
    with pytest.raises(ConfigError, match="reads only the intervals"):
        proxy_workload(run, Path("out"))


@pytest.mark.parametrize(
    ("workload", "version", "site", "overrides", "message"),
    [
        ("nope", "tuned", "local", {}, "no 'nope' in configs/workloads"),
        ("sfno-sm", "nope", "local", {}, "unknown version 'nope'"),
        ("sfno-sm", "tuned", "nope", {}, "no 'nope' in configs/sites"),
        ("sfno-sm", "tuned", "local", {"worker": 1}, "unknown TrainConfig settings: worker"),
        ("sfno-sm", "original", "local", {"layout": "single"}, "reads only the 'variables' layout"),
    ],
)
def test_wrong_settings_give_a_clear_error(workload, version, site, overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_run(workload, version, site, overrides=overrides).train_config(Path("out"))
