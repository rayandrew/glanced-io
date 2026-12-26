import json
import time
from pathlib import Path

from glanced_io.core import dist
from glanced_io.core.log import log


class Progress:
    """Log training progress and write the epoch times to ``epochs.json``."""

    def __init__(self, epochs: int, output_dir: Path, every: int = 100):
        self.epochs = epochs
        self.output = output_dir / "epochs.json"
        self.every = every
        self.records: list[dict] = []

    def start_epoch(self, steps: int) -> None:
        self.steps = steps
        self.done = 0
        self.started = time.perf_counter()

    def step(self) -> None:
        self.done += 1
        if self.done % self.every == 0 or self.done == self.steps:
            seconds = time.perf_counter() - self.started
            log.info(
                "epoch %d/%d step %d/%d %.3f s/step",
                len(self.records) + 1,
                self.epochs,
                self.done,
                self.steps,
                seconds / self.done,
            )

    def end_epoch(self) -> None:
        record = {
            "epoch": len(self.records) + 1,
            "steps": self.done,
            "seconds": round(time.perf_counter() - self.started, 3),
        }
        self.records.append(record)
        log.info("epoch %(epoch)d took %(seconds).1f s for %(steps)d steps", record)
        if dist.rank() == 0:
            self.output.write_text(json.dumps(self.records, indent=2) + "\n")
