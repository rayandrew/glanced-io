"""Find the best settings one at a time (OFAT), and the smallest dataset that still behaves the same."""

from collections.abc import Callable, Mapping
from typing import Any

from glanced_io.analysis.metrics import Metrics, fidelity

Settings = dict[str, Any]
Evaluate = Callable[[Settings], Metrics]


def scores(measured: list[Metrics], priority: float) -> list[float]:
    """Return ``priority * throughput + (1 - priority) * bandwidth``, with both scaled to 0..1."""

    def scaled(values: list[float]) -> list[float]:
        low, high = min(values), max(values)
        return [(value - low) / (high - low) if high > low else 0.0 for value in values]

    throughput = scaled([metrics.throughput for metrics in measured])
    bandwidth = scaled([metrics.bandwidth for metrics in measured])
    return [priority * t + (1 - priority) * b for t, b in zip(throughput, bandwidth, strict=True)]


def search(
    space: Mapping[str, list[Any]],
    start: Settings,
    evaluate: Evaluate,
    priority: float,
    stop_early: bool = False,
) -> Settings:
    """Try all values of one setting, keep the best and go on with the next setting.

    ``stop_early`` ends the search at the first setting that brings no gain, as in the paper's algorithm.
    """
    best = start
    for name, values in space.items():
        candidates = [best, *({**best, name: value} for value in values if value != best.get(name))]
        measured = [evaluate(settings) for settings in candidates]
        ranking = scores(measured, priority)
        winner = candidates[ranking.index(max(ranking))]
        print(f"\n{name}\n{'':2}{'value':>10} {'samples/s':>12} {'MB/s':>12} {'score':>8}")
        for settings, metrics, score in zip(candidates, measured, ranking, strict=True):
            mark = "*" if settings is winner else " "
            label = "default" if settings[name] is None else str(settings[name])
            print(f"{mark} {label:>10} {metrics.throughput:12.3f} {metrics.bandwidth:12.1f} {score:8.3f}")
        if stop_early and winner is best:
            break
        best = winner
    return best


def smallest_subset(
    num_files: int, evaluate: Callable[[int], Metrics], threshold: float, multiple: int
) -> int:
    """Halve the dataset until its fidelity to the full one drops below ``threshold`` percent."""
    full = evaluate(num_files)
    while (half := -(-num_files // 2 // multiple) * multiple) < num_files:
        close = fidelity(evaluate(half), full)
        print(f"{half} files: fidelity {close:.1f} %")
        if close < threshold:
            break
        num_files = half
    return num_files
