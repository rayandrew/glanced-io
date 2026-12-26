import gzip
import json

import pytest

from glanced_io.stats import summarize


def test_events_are_counted_and_timed(tmp_path):
    common = {"ph": "X", "cat": "POSIX", "pid": 1, "tid": 1, "args": {"hhash": "h"}}
    events = [("pread", 1000), ("pread", 3000), ("open", 500)]
    lines = [
        json.dumps({"id": index, "name": name, "ts": 10000 * (index + 1), "dur": duration} | common)
        for index, (name, duration) in enumerate(events)
    ]
    trace = "[\n" + "\n".join(lines) + "\n]\n"
    (tmp_path / "trace-1-of-1.pfw.gz").write_bytes(gzip.compress(trace.encode()))
    rows = [line.split() for line in summarize(tmp_path).splitlines()[1:]]
    assert rows == [["pread", "2", "0.004", "2.000"], ["open", "1", "0.001", "0.500"]]


def test_a_folder_without_traces_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="trace files"):
        summarize(tmp_path)
