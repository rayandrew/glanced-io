from pathlib import Path
from typing import Any

import yaml

from glanced_io.config import ConfigError, Run
from glanced_io.data.era5 import GRIDS, INTERVALS, TRAINING_VARIABLES


def workload(
    run: Run, output_dir: Path, num_files: int | None = None, generate: bool = False
) -> dict[str, Any]:
    """Describe a run as a DLIO workload with the measured compute and preprocess times."""
    train = run.train_config(output_dir)
    if train.pipeline == "original":
        raise ConfigError("the proxy copies the optimized pipeline, so use 'optimized' or 'tuned'")
    if train.intervals != list(INTERVALS):
        raise ConfigError(f"the proxy reads only the intervals {list(INTERVALS)}")
    proxy = run.spec["proxy"]
    record = [len(TRAINING_VARIABLES), *GRIDS[train.size].shape]
    single = train.layout == "single"
    hdf5 = (
        {"num_dset_per_record": 1, "chunk_dims": [1, *record]}
        if single
        else {"num_dset_per_record": record[0]}
    )
    num_files = num_files or proxy["num_files"]
    data_dir = Path(run.site.data_root) / "proxy" / f"{run.data_dir.name}-{train.layout}-{num_files}"
    return {
        "model": {"name": f"{run.workload}-{run.version}"},
        "framework": "pytorch",
        "workflow": {"generate_data": generate, "train": not generate, "checkpoint": False},
        "dataset": {
            "format": "hdf5",
            "data_folder": str(data_dir),
            "num_files_train": num_files,
            "record_dims": record,
            "record_element_type": "float32",
            "hdf5": hdf5,
        },
        "reader": {
            "data_loader": "pytorch",
            "reader_classname": "glanced_io.proxy.reader.ERA5Reader",
            "batch_size": 1,
            "disable_collation": True,
            "pin_memory": False,
            "sample_shuffle": "seed",
            "read_threads": train.num_workers,
            # DLIO counts batches per rank here, not per worker.
            "prefetch_size": train.prefetch_factor * max(1, train.num_workers),
            "transformed_record_dims": [2, *record],
            "transformed_record_element_type": "float32",
            "preprocess_time": proxy["preprocess_time"],
        },
        "train": {
            "epochs": train.epochs,
            "total_training_steps": train.max_steps,
            "seed": train.seed,
            "seed_change_epoch": True,
            "computation_time": proxy["computation_time"],
        },
        "output": {"folder": str(output_dir)},
    }


def arguments(output_dir: Path) -> list[str]:
    return [f"--config-dir={output_dir / 'dlio'}", "workload=run", f"hydra.run.dir={output_dir}"]


def save(values: dict[str, Any], output_dir: Path) -> None:
    path = output_dir / "dlio" / "workload" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(values, sort_keys=False))
