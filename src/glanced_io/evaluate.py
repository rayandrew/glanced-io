import json
import os
from pathlib import Path
from typing import Any

from glanced_io import runs
from glanced_io.analysis.metrics import Metrics, measure
from glanced_io.config import ConfigError, Run
from glanced_io.proxy import config as proxy_config


class Evaluator:
    """Measure settings with the proxy.

    ``journal`` keeps the results, so a search that stopped goes on without a repeat of finished runs.
    A later search repeats the runs that got used nodes, unless ``reuse_nodes`` is set.
    """

    def __init__(self, journal: Path, reuse_nodes: bool = False):
        self.journal = journal
        self.results: list[dict[str, Any]] = json.loads(journal.read_text()) if journal.exists() else []
        self.usable = [result for result in self.results if result["fresh_nodes"] or reuse_nodes]
        self.nodes = runs.FreshNodes(reuse_nodes)

    def __call__(self, run: Run, num_files: int) -> Metrics:
        settings = _settings(run, num_files)
        for result in self.usable:
            if result["settings"] == settings:
                return Metrics(**result["metrics"])
        job = runs.proxy(run, num_files)
        if not job.data_dir.exists():
            self.nodes.start(runs.proxy(run, num_files, generate=True))
        elif (files := sum(1 for _ in (job.data_dir / "train").glob("*"))) != num_files:
            raise ConfigError(
                f"{job.data_dir} has {files} of {num_files} files. "
                "Wait for the job that writes it, or delete it if no job does"
            )
        fresh = self.nodes.start(job)
        metrics = measure(job.output_dir)
        result = {
            "output_dir": str(job.output_dir),
            "fresh_nodes": fresh,
            "settings": settings,
            "metrics": vars(metrics),
        }
        self.results.append(result)
        self.usable.append(result)
        self._save()
        return metrics

    def _save(self) -> None:
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        partial = self.journal.with_suffix(f".{os.getpid()}.tmp")
        partial.write_text(json.dumps(self.results, indent=2) + "\n")
        partial.replace(self.journal)


def _settings(run: Run, num_files: int) -> dict[str, Any]:
    """Return all that can change the result of a proxy run."""
    workload = proxy_config.workload(run, Path(), num_files)
    names = ("ranks_per_node", "launcher", "launcher_options", "env", "unset_env")
    site = {name: getattr(run.site, name) for name in names}
    return site | {"nodes": run.nodes} | {name: workload[name] for name in ("dataset", "reader", "train")}
