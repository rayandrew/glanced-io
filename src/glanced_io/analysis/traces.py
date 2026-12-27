"""Read the traces of one run."""

import gzip
import json
import zlib
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dftracer.utils.trace import TraceViewer


class TraceError(ValueError):
    pass


def host_names(run_dir: Path) -> set[str]:
    """Return the nodes that the traces of a run name. Broken files of a failed run do not count."""
    names = set()
    for path in run_dir.glob("*.pfw.gz"):
        with suppress(OSError, EOFError, ValueError, zlib.error), gzip.open(path, "rt") as lines:
            for line in lines:
                if '"HH"' in line and (event := json.loads(line.rstrip().rstrip(",")))["name"] == "HH":
                    names.add(event["args"]["name"])
                    break
    return names


@contextmanager
def open_traces(run_dir: Path) -> "Iterator[TraceViewer]":
    """Read the traces in ``run_dir`` without a change to the folder, so it can be read-only."""
    from dftracer.utils.trace import TraceViewer

    if not any(run_dir.glob("*.pfw.gz")):
        raise FileNotFoundError(f"no .pfw.gz trace files in {run_dir}")
    with TemporaryDirectory() as index:
        yield TraceViewer(f"{run_dir}/", index_dir=index)


def summarize(run_dir: Path, top: int = 20) -> str:
    """Count and time the events in all trace files of one run."""
    with open_traces(run_dir) as traces:
        events = traces.group_by("name").agg("count", "sum:dur").collect().to_pandas()
    rows = events.sort_values("sum_dur", ascending=False).head(top)
    lines = [f"{'event':40} {'count':>12} {'total s':>14} {'mean ms':>12}"]
    for name, count, total in zip(rows["name"], rows["count"], rows["sum_dur"], strict=True):
        lines.append(f"{name[:40]:40} {count:12d} {total / 1e6:14.3f} {total / count / 1e3:12.3f}")
    return "\n".join(lines)
