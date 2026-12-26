from pathlib import Path


def summarize(trace_dir: Path, top: int = 20) -> str:
    """Count and time the events in all trace files of one run."""
    from dftracer.utils.trace import TraceViewer

    if not any(trace_dir.glob("*.pfw.gz")):
        raise FileNotFoundError(f"no .pfw.gz trace files in {trace_dir}")
    events = TraceViewer(f"{trace_dir}/").group_by("name").agg("count", "sum:dur").collect()
    rows = events.to_pandas().sort_values("sum_dur", ascending=False).head(top)
    lines = [f"{'event':40} {'count':>12} {'total s':>14} {'mean ms':>12}"]
    for name, count, total in zip(rows["name"], rows["count"], rows["sum_dur"], strict=True):
        lines.append(f"{name[:40]:40} {count:12d} {total / 1e6:14.3f} {total / count / 1e3:12.3f}")
    return "\n".join(lines)
