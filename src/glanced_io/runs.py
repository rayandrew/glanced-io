"""Start one run: a training, its proxy or the job that writes data."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from glanced_io import launch
from glanced_io.analysis.traces import host_names
from glanced_io.config import Run, launchers
from glanced_io.proxy import config as proxy_config


class RunFailed(RuntimeError):
    def __init__(self, status: int, output_dir: Path):
        super().__init__(f"the run stopped with status {status}, see {output_dir / 'output.log'}")
        self.status = status


@dataclass(frozen=True)
class Job:
    run: Run
    data_dir: Path
    output_dir: Path
    prepare: Callable[[], None]
    module: str
    arguments: list[str]
    traced: bool = False
    ranks_per_node: int | None = None

    def command(self, avoid: Iterable[str] = ()) -> list[str]:
        return launch.command(
            self.run,
            self.module,
            self.arguments,
            traced=self.traced,
            ranks_per_node=self.ranks_per_node,
            avoid=avoid,
        )

    def start(self, avoid: Iterable[str] = ()) -> Path:
        """Run on nodes that are not in ``avoid`` and return the output folder."""
        self.output_dir.mkdir(parents=True)
        self.prepare()
        if status := launch.execute(self.run, self.command(avoid), self.output_dir):
            raise RunFailed(status, self.output_dir)
        return self.output_dir


def training(run: Run, traced: bool = True) -> Job:
    output_dir = launch.new_output_dir(run, "train")
    settings = run.train_config(output_dir)
    path = output_dir / "config.json"
    return Job(
        run,
        Path(settings.data_dir),
        output_dir,
        lambda: settings.save(path),
        "glanced_io.train",
        [str(path)],
        traced,
    )


def data(run: Run, source: str | None = None, max_files: int | None = None) -> Job:
    from glanced_io.data import make  # It loads PyTorch, which is slow on a shared file system.

    output_dir = launch.new_output_dir(run, "data")
    settings = run.data_config(output_dir, source, max_files)
    count = len(make.file_names(settings))
    print(f"{count} files, {count * make.bytes_per_file(settings) / 1e9:.1f} GB in {settings.data_dir}")
    path = output_dir / "config.json"
    return Job(
        run,
        Path(settings.data_dir),
        output_dir,
        lambda: settings.save(path),
        "glanced_io.data.make",
        [str(path)],
        ranks_per_node=run.site.data_ranks_per_node,
    )


def proxy(run: Run, num_files: int | None = None, generate: bool = False, traced: bool = True) -> Job:
    output_dir = launch.new_output_dir(run, "proxy")
    workload = proxy_config.workload(run, output_dir, num_files, generate)
    data_dir = Path(workload["dataset"]["data_folder"])

    def prepare() -> None:
        if generate:
            from glanced_io.data import make

            make.create_train_dir(data_dir, run.train.get("stripe"))
        proxy_config.save(workload, output_dir)

    arguments = proxy_config.arguments(output_dir)
    return Job(run, data_dir, output_dir, prepare, "dlio_benchmark.main", arguments, traced)


class FreshNodes:
    """Start each job on nodes that have not touched its data.

    Linux keeps files in memory after a run, so a second run on the same nodes looks too fast.
    ``nodes.jsonl`` in the output folder keeps the nodes of each dataset for all later runs.
    """

    def __init__(self, reuse: bool = False):
        self.reuse = reuse

    def start(self, job: Job) -> bool:
        """Run ``job`` and return whether all its nodes were new to the data."""
        used = self._used(job)
        if used and not self.reuse and "avoid" not in launchers()[job.run.site.launcher]:
            launch.warn(f"{job.run.site.launcher} cannot choose nodes, so this run can look too fast")
        try:
            job.start(() if self.reuse else sorted(used))
        finally:
            started = (job.output_dir / "run.json").exists()
            fresh = started and self._record(job)
        return fresh

    def _used(self, job: Job) -> set[str]:
        """Return the nodes that other jobs with the same data used."""
        path = _history(job)
        records = map(json.loads, path.read_text().splitlines()) if path.exists() else ()
        mine, data_dir = str(job.output_dir), str(job.data_dir.resolve())
        return {
            host
            for record in records
            if record["data_dir"] == data_dir and record["output_dir"] != mine
            for host in record["hosts"]
        }

    def _record(self, job: Job) -> bool:
        hosts = host_names(job.output_dir)
        record = {
            "data_dir": str(job.data_dir.resolve()),
            "output_dir": str(job.output_dir),
            "hosts": sorted(hosts),
        }
        # Write first and read after, so that one of two parallel jobs always sees the other.
        with _history(job).open("a") as history:
            history.write(json.dumps(record) + "\n")
        used = self._used(job)
        if len(hosts) < job.run.nodes and not self.reuse:
            launch.warn(f"the traces name {len(hosts)} of {job.run.nodes} nodes, a later run can get others")
        if again := hosts & used:
            launch.warn(f"{len(again)} of {len(hosts)} nodes can have this data in memory already")
        return len(hosts) >= job.run.nodes and not again


def _history(job: Job) -> Path:
    return Path(job.run.site.output_root) / "nodes.jsonl"
