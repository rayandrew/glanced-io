import time
from pathlib import Path

import h5py
import numpy as np
from dlio_benchmark.reader.hdf5_reader import HDF5Reader
from dlio_benchmark.utils.utility import dft_ai, sample_time

from glanced_io.data.era5 import HOURS_PER_FILE, INTERVALS

CHUNK = 2**20


def target_file(file: str, steps: int) -> str:
    """Return the DLIO file ``steps`` after ``file``, or the last file."""
    path = Path(file)
    prefix, index, of, total = path.stem.rsplit("_", 3)
    target = min(int(index) + steps, int(total) - 1)
    return str(path.with_stem(f"{prefix}_{target:0{len(index)}}_{of}_{total}"))


def keep_busy(buffer: np.ndarray, seconds: float) -> None:
    """Do arithmetic over ``buffer`` for ``seconds``, to load the CPU and memory like real work."""
    end = time.perf_counter() + seconds
    start = 0
    while time.perf_counter() < end:
        chunk = buffer[start : start + CHUNK]
        np.multiply(chunk, 0.997, out=chunk)
        np.add(chunk, 0.003, out=chunk)
        start = start + CHUNK if start + CHUNK < buffer.size else 0


class ERA5Reader(HDF5Reader):
    """Read an input file and a target file for each sample, as the training code does."""

    def __init__(self, dataset_type, thread_index, epoch):
        super().__init__(dataset_type, thread_index, epoch)
        args = self._args
        self.rng = np.random.default_rng([args.seed, args.my_rank, abs(thread_index)])
        self.buffer = self.rng.random(int(np.prod(args.record_dims)), dtype=np.float32)

    def open(self, filename):
        steps = int(self.rng.choice(INTERVALS)) // HOURS_PER_FILE
        return [h5py.File(name, "r") for name in (filename, target_file(filename, steps))]

    def close(self, filename):
        for file in self.open_file_map[filename]:
            file.close()

    def get_sample(self, filename, sample_index):
        size = sum(
            file[f"records_{index}"][sample_index].nbytes
            for file in self.open_file_map[filename]
            for index in self.dataset_indices
        )
        dft_ai.update(image_size=size)

    @dft_ai.data.preprocess
    def preprocess(self, a=None):
        keep_busy(self.buffer, sample_time(self._args.preprocess_time, self.rng))
        return a
