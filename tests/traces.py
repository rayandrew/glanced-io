"""Small DFTracer files for tests."""

import gzip
import json
from pathlib import Path


def write_trace(folder: Path, events: list[tuple], host: str = "node1", pid: int = 1) -> None:
    """Write one trace file. An event is a name, a start, a duration and maybe the bytes read."""
    common = {"cat": "POSIX", "pid": pid, "tid": pid}
    name = {"id": 1, "name": "HH", "ph": "M", "args": {"hhash": host, "name": host, "value": host}}
    lines = [json.dumps(name | common)]
    for index, (event, start, duration, *size) in enumerate(events, start=2):
        args = {"hhash": host} | ({"ret": size[0]} if size else {})
        values = {"id": index, "name": event, "ph": "X", "ts": start, "dur": duration, "args": args}
        lines.append(json.dumps(values | common))
    folder.mkdir(parents=True, exist_ok=True)
    trace = "[\n" + "\n".join(lines) + "\n]\n"
    (folder / f"{host}-{pid}.pfw.gz").write_bytes(gzip.compress(trace.encode()))
