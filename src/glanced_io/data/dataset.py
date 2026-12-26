"""The two ERA5 data pipelines that the paper compares."""

from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, TypeVar

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Normalize

from glanced_io.config import TrainConfig
from glanced_io.core import dist, tracing
from glanced_io.core.tracing import ai
from glanced_io.data.era5 import HOURS_PER_FILE, TRAINING_VARIABLES

T = TypeVar("T")


class Normalization(NamedTuple):
    latitude: np.ndarray
    inputs: Normalize
    differences: dict[int, Normalize]


def load_normalization(data_dir: Path, intervals: list[int]) -> Normalization:
    def load(name: str) -> np.ndarray:
        with np.load(data_dir / f"{name}.npz") as values:
            return np.concatenate([values[variable] for variable in TRAINING_VARIABLES])

    differences = {}
    for hours in intervals:
        std = load(f"normalize_diff_std_{hours}")
        differences[hours] = Normalize(np.zeros_like(std), std)
    return Normalization(
        latitude=np.load(data_dir / "lat.npy"),
        inputs=Normalize(load("normalize_mean"), load("normalize_std")),
        differences=differences,
    )


def list_files(train_dir: Path, years: list[int]) -> list[str]:
    files = sorted(str(path) for path in train_dir.glob("*.h5"))
    if years:
        files = [file for file in files if int(Path(file).name.split("_")[0]) in years]
    return files


class ERA5Dataset(Dataset):
    """Pairs of a state and its normalized change after a random number of hours."""

    @ai.data.init
    def __init__(self, config: TrainConfig):
        self.train_dir = Path(config.data_dir) / "train"
        self.data_dir = Path(config.data_dir)
        self.output_dir = Path(config.output_dir)
        self.intervals = config.intervals
        self.rank, self.world_size = dist.rank(), dist.size()
        self.tracer = None

        self.normalization = self._load(lambda: load_normalization(self.data_dir, config.intervals))
        files = self._load(lambda: list_files(self.train_dir, config.years))
        last_targets = max(config.intervals) // HOURS_PER_FILE
        self.files = files[:-last_targets]
        if not self.files:
            raise FileNotFoundError(f"need more than {last_targets} files in {self.train_dir}")

    def _load(self, load: Callable[[], T]) -> T:
        """Load shared startup data. Each rank reads it, unless a subclass overrides this."""
        return load()

    def __len__(self) -> int:
        return len(self.files)

    @ai.data.derive("worker.init")
    def worker_init(self, worker_id: int) -> None:
        self.tracer = tracing.start(self.output_dir, self.data_dir, self.rank, self.world_size)

    def __del__(self):
        if getattr(self, "tracer", None):
            self.tracer.finalize()

    def target_file(self, file: str, hours: int) -> str:
        """Return the file ``hours`` after ``file``, which can be in the next year."""
        steps = hours // HOURS_PER_FILE
        year, index = map(int, Path(file).stem.split("_"))
        target = self.train_dir / f"{year}_{index + steps:04}.h5"
        if target.exists():
            return str(target)
        left_in_year = max(
            step for step in range(steps) if (self.train_dir / f"{year}_{index + step:04}.h5").exists()
        )
        return str(self.train_dir / f"{year + 1}_{steps - left_in_year - 1:04}.h5")

    @ai.data.item
    def __getitem__(self, index: int):
        file = self.files[index]
        inputs = self.read(file)
        hours = int(np.random.choice(self.intervals))
        targets = self.read(self.target_file(file, hours))
        with ai.data.preprocess:
            return self.preprocess(inputs, targets, hours)

    @abstractmethod
    def read(self, file: str): ...

    @abstractmethod
    def preprocess(self, inputs, targets, hours: int): ...


class OriginalDataset(ERA5Dataset):
    """The pipeline as the authors of the models wrote it."""

    def read(self, file: str) -> dict[str, np.ndarray]:
        with h5py.File(file, "r") as data:
            return {name: np.array(data[name]) for name in TRAINING_VARIABLES}

    def preprocess(self, inputs, targets, hours: int):
        inputs = np.stack([inputs[name] for name in TRAINING_VARIABLES], axis=0)
        targets = np.stack([targets[name] for name in TRAINING_VARIABLES], axis=0)
        normalize = self.normalization.differences[hours]
        difference = torch.stack([normalize(torch.from_numpy(targets - inputs))], dim=0)
        interval = torch.from_numpy(np.array([hours])).to(torch.float32) / 10.0
        return (
            self.normalization.inputs(torch.from_numpy(inputs)),
            difference,
            torch.from_numpy(normalize.mean),
            torch.from_numpy(normalize.std),
            interval,
            list(TRAINING_VARIABLES),
        )

    @staticmethod
    @ai.derive("collate")
    def collate(batch: list[tuple]) -> tuple:
        *tensors, names = zip(*batch, strict=True)
        return *(torch.stack(items) for items in tensors), names[0]


class OptimizedDataset(ERA5Dataset):
    """Shared startup reads, plain HDF5 reads and samples that are already a batch of one."""

    def __init__(self, config: TrainConfig):
        super().__init__(config)
        self.single_dataset = config.layout == "single"

    def _load(self, load: Callable[[], T]) -> T:
        return dist.once_per_node(load)

    def read(self, file: str) -> np.ndarray | list[np.ndarray]:
        with h5py.File(file, "r") as data:
            if self.single_dataset:
                return data["data"][:]
            return [data[name][:] for name in TRAINING_VARIABLES]

    def preprocess(self, inputs, targets, hours: int):
        inputs, targets = (
            torch.from_numpy(fields if self.single_dataset else np.stack(fields))
            for fields in (inputs, targets)
        )
        return (
            self.normalization.inputs(inputs).unsqueeze(0),
            self.normalization.differences[hours](targets - inputs).unsqueeze(0),
            torch.tensor([hours / 10.0]),
        )
