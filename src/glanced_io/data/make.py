"""Write a training dataset, from random numbers or from per-variable ERA5 files."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from glanced_io.config import ConfigError, DataConfig
from glanced_io.core import dist, log
from glanced_io.data.dataset import list_files
from glanced_io.data.era5 import GRIDS, TRAINING_VARIABLES


def variables(config: DataConfig) -> tuple[str, ...]:
    if config.training_variables_only or config.layout == "single":
        return TRAINING_VARIABLES
    return GRIDS[config.size].variables


def bytes_per_file(config: DataConfig) -> int:
    height, width = GRIDS[config.size].shape
    return 4 * len(variables(config)) * height * width


def file_names(config: DataConfig) -> list[str]:
    if config.source:
        names = [Path(file).name for file in list_files(Path(config.source) / "train", config.years)]
    else:
        names = GRIDS[config.size].file_names(config.years)
    if not names:
        raise ConfigError(f"no .h5 files for these years in {config.source}/train")
    return names[: config.max_files]


def on_lustre(path: Path) -> bool:
    if not shutil.which("lfs"):
        return False
    return subprocess.run(["lfs", "getname", str(path)], capture_output=True).returncode == 0


def stripe_options(stripe: str) -> list[str]:
    """Turn ``COUNTxMIB``, such as ``2x128`` or ``allx64``, into options of ``lfs setstripe``."""
    match = re.fullmatch(r"(all|\d+)x(\d+)", stripe)
    if not match:
        raise ConfigError(f"expected a stripe such as 2x128 or allx64, got '{stripe}'")
    count, mib = match.groups()
    return ["-c", "-1" if count == "all" else count, "-S", f"{mib}M"]


def create_train_dir(data_dir: Path, stripe: str | None = None) -> None:
    """Make an empty ``train`` folder whose files get this Lustre striping."""
    options = stripe_options(stripe) if stripe else None
    train_dir = data_dir / "train"
    if train_dir.exists() and any(train_dir.iterdir()):
        raise FileExistsError(f"{train_dir} already has files")
    train_dir.mkdir(parents=True, exist_ok=True)
    if options:
        if on_lustre(train_dir):
            subprocess.run(["lfs", "setstripe", *options, str(train_dir)], check=True)
        else:
            log.log.warning("cannot set Lustre striping on %s", train_dir)


def write_sample(path: Path, fields: dict[str, np.ndarray], layout: str) -> None:
    with h5py.File(path, "w", libver="latest") as file:
        if layout == "single":
            data = np.stack(list(fields.values()))
            file.create_dataset("data", data=data, chunks=data.shape)
        else:
            for name, values in fields.items():
                file.create_dataset(name, data=values)


def write_random_statistics(config: DataConfig, target: Path) -> None:
    """Write the grid and the exact mean and deviation of uniform random numbers."""
    height, width = GRIDS[config.size].shape
    np.save(target / "lat.npy", np.linspace(-90, 90, height, dtype=np.float32))
    np.save(target / "lon.npy", np.linspace(0, 360, width, endpoint=False, dtype=np.float32))

    def save(name: str, value: float) -> None:
        np.savez(target / f"{name}.npz", **{key: np.full(1, value, np.float32) for key in names})

    names = variables(config)
    save("normalize_mean", 0.5)
    save("normalize_std", 12**-0.5)
    for hours in config.intervals:
        save(f"normalize_diff_mean_{hours}", 0.0)
        save(f"normalize_diff_std_{hours}", 6**-0.5)


def prepare(config: DataConfig, target: Path) -> None:
    create_train_dir(target, config.stripe)
    if config.source:
        for path in Path(config.source).glob("*.np[yz]"):
            shutil.copy2(path, target)
    else:
        write_random_statistics(config, target)


def main() -> None:
    config = DataConfig.load(sys.argv[1])
    log.configure(Path(config.output_dir))
    target = Path(config.data_dir)
    if dist.rank() == 0:
        prepare(config, target)
    dist.world().barrier()

    names = variables(config)
    shape = GRIDS[config.size].shape
    rng = np.random.default_rng([config.seed, dist.rank()])
    mine = file_names(config)[dist.rank() :: dist.size()]
    for done, name in enumerate(mine, start=1):
        if config.source:
            with h5py.File(Path(config.source) / "train" / name, "r") as file:
                fields = {key: file[key][:] for key in names}
        else:
            fields = {key: rng.random(shape, dtype=np.float32) for key in names}
        write_sample(target / "train" / name, fields, config.layout)
        if done % 100 == 0 or done == len(mine):
            log.log.info("wrote %d of %d files on this rank", done, len(mine))
    dist.world().barrier()


if __name__ == "__main__":
    main()
