"""The one place that imports DFTracer. Without ``DFTRACER_ENABLE=1`` all calls do nothing."""

from pathlib import Path

from dftracer.python import ai, dftracer

__all__ = ["ai", "start"]


def start(output_dir: Path, data_dir: Path, rank: int, size: int) -> dftracer:
    return dftracer.initialize_log(
        logfile=str(output_dir / f"trace-{rank + 1}-of-{size}.pfw"),
        data_dir=str(data_dir),
        process_id=rank,
    )
