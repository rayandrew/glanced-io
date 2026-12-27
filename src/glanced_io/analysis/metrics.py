"""The two metrics of the paper, and how close two runs are."""

from dataclasses import astuple, dataclass
from pathlib import Path
from statistics import fmean

from glanced_io.analysis.traces import TraceError, open_traces

EPOCHS = 'name == "epoch.block" or name == "epoch"'
STEPS = 'name == "compute"'
READS = 'cat == "POSIX" and ret > 0 and (name == "pread" or name == "pread64" or name == "read")'


@dataclass(frozen=True)
class Metrics:
    """Means over the epochs of a run."""

    throughput: float
    """Steps of all ranks per second."""
    bandwidth: float
    """MB per second, from the first read of an epoch to its last."""


def measure(run_dir: Path) -> Metrics:
    with open_traces(run_dir) as traces:
        epochs = traces.filter(EPOCHS).select("hhash", "pid", "ts", "dur").collect().to_pandas()
        if epochs.empty:
            raise TraceError(f"no epochs in the traces of {run_dir}")
        epochs = epochs.sort_values("ts")
        epochs["end"] = epochs["ts"] + epochs["dur"]
        epochs["number"] = epochs.groupby(["hhash", "pid"]).cumcount()
        windows = epochs.groupby("number").agg({"ts": "min", "end": "max"}).itertuples(index=False)
        # The plans of one session share a single pass over the files.
        with traces.session() as session:
            pending = [
                (
                    end - begin,
                    session.collect(_total(traces.filter(STEPS).time_range(begin, end), "count")),
                    session.collect(
                        _total(
                            traces.filter(READS).time_range(begin, end),
                            "count",
                            "sum:ret",
                            "min:ts",
                            "max:ts",
                        )
                    ),
                )
                for begin, end in windows
            ]
        results = [(duration, _row(steps), _row(reads)) for duration, steps, reads in pending]
    return Metrics(
        throughput=fmean(steps["count"] / duration * 1e6 for duration, steps, _ in results),
        bandwidth=fmean(_bandwidth(reads) for *_, reads in results),
    )


def _total(events, *aggregates: str):
    return events.group_by().agg(*aggregates)


def _row(handle) -> dict[str, float]:
    rows = handle.result().to_pandas().to_dict("records")
    return rows[0] if rows else {"count": 0}


def _bandwidth(reads: dict[str, float]) -> float:
    if not reads["count"] or reads["max_ts"] == reads["min_ts"]:
        return 0.0
    return reads["sum_ret"] / (reads["max_ts"] - reads["min_ts"])


def fidelity(target: Metrics, baseline: Metrics) -> float:
    """Return how close ``target`` is to ``baseline`` in percent. 100 means equal."""
    pairs = zip(astuple(target), astuple(baseline), strict=True)
    return 100 * fmean(_accuracy(value, reference) for value, reference in pairs)


def _accuracy(value: float, reference: float) -> float:
    if reference == 0:
        return float(value == 0)
    return 1 - abs(value - reference) / reference


def table(run_dirs: list[Path]) -> str:
    """Show the metrics of each run and its fidelity to the first one."""
    measured = [measure(run_dir) for run_dir in run_dirs]
    lines = [f"{'samples/s':>12} {'MB/s':>12} {'fidelity %':>12}  run"]
    for run_dir, metrics in zip(run_dirs, measured, strict=True):
        close = fidelity(metrics, measured[0])
        lines.append(f"{metrics.throughput:12.3f} {metrics.bandwidth:12.1f} {close:12.1f}  {run_dir}")
    return "\n".join(lines)
