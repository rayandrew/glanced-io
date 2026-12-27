"""Turn the step times in a trace into the time distributions of the DLIO proxy."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np

from glanced_io.analysis.traces import TraceError, open_traces

EVENTS = {"computation_time": "fetch.block", "preprocess_time": "preprocess"}
MAX_SAMPLES = 20_000
BOUND_PERCENTILES = (90, 92.5, 95, 97.5, 99, 100)

Params = dict[str, float]


@dataclass(frozen=True)
class Family:
    """A distribution with the names that DLIO uses for its parameters."""

    size: int
    estimate: Callable[[np.ndarray, np.ndarray], Params]
    log_density: Callable[..., np.ndarray]


def _mean_and_deviation(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    mean = np.average(values, weights=weights)
    deviation = math.sqrt(np.average((values - mean) ** 2, weights=weights))
    return float(mean), max(deviation, 1e-6 * abs(mean), 1e-12)


def _normal(times: np.ndarray, weights: np.ndarray) -> Params:
    mean, stdev = _mean_and_deviation(times, weights)
    return {"mean": mean, "stdev": stdev}


def _lognormal(times: np.ndarray, weights: np.ndarray) -> Params:
    mean, sigma = _mean_and_deviation(np.log(times), weights)
    return {"mean": mean, "sigma": sigma}


def _exponential(times: np.ndarray, weights: np.ndarray) -> Params:
    return {"scale": float(np.average(times, weights=weights))}


def _gamma(times: np.ndarray, weights: np.ndarray) -> Params:
    # Closed form of Ye and Chen (2017), https://doi.org/10.1080/00031305.2016.1209129
    logs = np.log(times)
    mean = np.average(times, weights=weights)
    covariance = np.average(times * logs, weights=weights) - mean * np.average(logs, weights=weights)
    scale = max(float(covariance), 1e-9 * float(mean))
    return {"shape": float(mean) / scale, "scale": scale}


def _weibull(times: np.ndarray, weights: np.ndarray) -> Params:
    member = weights > 0
    logs, weights = np.log(times[member]), weights[member]
    log_weights = np.log(weights)

    def powers(shape: float) -> tuple[np.ndarray, float]:
        """Return ``weights * times**shape`` over its largest value, and the log of that value."""
        exponents = shape * logs + log_weights
        return np.exp(exponents - exponents.max()), float(exponents.max())

    mean_log = np.average(logs, weights=weights)
    low, high = 1e-2, 1e4
    for _ in range(50):
        shape = math.sqrt(low * high)
        scaled, _ = powers(shape)
        if scaled @ logs / scaled.sum() - 1 / shape > mean_log:
            high = shape
        else:
            low = shape
    scaled, largest = powers(shape)
    return {"shape": shape, "scale": math.exp((largest + math.log(scaled.sum() / weights.sum())) / shape)}


def _normal_log_density(times: np.ndarray, mean: float, stdev: float) -> np.ndarray:
    return -0.5 * ((times - mean) / stdev) ** 2 - math.log(stdev * math.sqrt(2 * math.pi))


FAMILIES = {
    "normal": Family(2, _normal, _normal_log_density),
    "lognormal": Family(
        2,
        _lognormal,
        lambda times, mean, sigma: _normal_log_density(np.log(times), mean, sigma) - np.log(times),
    ),
    "exponential": Family(1, _exponential, lambda times, scale: -times / scale - math.log(scale)),
    "gamma": Family(
        2,
        _gamma,
        lambda times, shape, scale: (
            (shape - 1) * np.log(times) - times / scale - math.lgamma(shape) - shape * math.log(scale)
        ),
    ),
    "weibull": Family(
        2,
        _weibull,
        lambda times, shape, scale: (
            math.log(shape / scale)
            + (shape - 1) * np.log(times / scale)
            - np.exp(np.minimum(shape * np.log(times / scale), 700))
        ),
    ),
}


def _two_groups(times: np.ndarray) -> np.ndarray:
    """Split the times where the two groups differ most, and mark the members of each."""
    ordered = np.sort(times)
    below = np.arange(1, len(ordered))
    sums = np.cumsum(ordered)
    means = sums[:-1] / below, (sums[-1] - sums[:-1]) / (len(ordered) - below)
    split = ordered[np.argmax(below * (len(ordered) - below) * (means[1] - means[0]) ** 2)]
    return np.stack([times <= split, times > split]).astype(float)


def _expectation_maximization(times: np.ndarray, names: tuple[str, ...], shares: np.ndarray):
    """Fit one distribution for each name. Return the log-likelihood, the weights and the parameters."""
    families = [FAMILIES[name] for name in names]
    previous = -math.inf
    for _ in range(100):
        weights = shares.mean(axis=1)
        if weights.min() * len(times) < 5:
            return None
        params = [family.estimate(times, share) for family, share in zip(families, shares, strict=True)]
        log_densities = np.stack(
            [
                math.log(weight) + family.log_density(times, **values)
                for family, weight, values in zip(families, weights, params, strict=True)
            ]
        )
        largest = log_densities.max(axis=0)
        densities = np.exp(log_densities - largest)
        total = densities.sum(axis=0)
        likelihood = float((largest + np.log(total)).sum())
        if len(names) == 1 or abs(likelihood - previous) < 1e-6 * abs(likelihood):
            break
        previous = likelihood
        shares = densities / total
    return likelihood, weights, params


def fit(times: np.ndarray) -> dict[str, Any]:
    """Return the distribution, or the mixture of two, with the lowest BIC in the form that DLIO reads."""
    times = np.sort(times[times > 0])
    if len(times) < 10:
        raise TraceError(f"a fit needs at least 10 step times, got {len(times)}")
    if len(times) > MAX_SAMPLES:
        times = np.random.default_rng(0).choice(times, MAX_SAMPLES, replace=False)
    single, double = np.ones((1, len(times))), _two_groups(times)
    best = None
    for names in [*((name,) for name in FAMILIES), *combinations_with_replacement(FAMILIES, 2)]:
        result = _expectation_maximization(times, names, single if len(names) == 1 else double)
        if result is None:
            continue
        likelihood, weights, params = result
        free = sum(FAMILIES[name].size for name in names) + len(names) - 1
        score = free * math.log(len(times)) - 2 * likelihood
        if best is None or score < best[0]:
            components = [{"type": name, **values} for name, values in zip(names, params, strict=True)]
            best = score, weights, components
    _, weights, components = best
    if len(components) == 1:
        return _with_bound(components[0], times)
    parts = [{"weight": float(w), "params": item} for w, item in zip(weights, components, strict=True)]
    return _with_bound({"type": "mixture", "components": parts}, times)


def _with_bound(distribution: dict[str, Any], times: np.ndarray) -> dict[str, Any]:
    """Add the ``max_bound`` that brings the mean of DLIO's draws closest to the measured mean."""
    from dlio_benchmark.utils.utility import sample_time

    def distance(bound: float) -> float:
        rng = np.random.default_rng(0)
        draws = [sample_time({**distribution, "max_bound": bound}, rng) for _ in range(4000)]
        return abs(float(np.mean(draws)) - float(times.mean()))

    bounds = [float(value) for value in np.percentile(times, BOUND_PERCENTILES)]
    return {**distribution, "max_bound": min(bounds, key=distance)}


def fit_run(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Fit the compute time and the preprocess time of one run."""
    with open_traces(run_dir) as traces, traces.session() as session:
        pending = {
            setting: session.collect(traces.filter(f'name == "{event}"').select("dur"))
            for setting, event in EVENTS.items()
        }
    fitted = {}
    for setting, handle in pending.items():
        events = handle.result().to_pandas()
        if events.empty:
            raise TraceError(f"no '{EVENTS[setting]}' events in {run_dir}, give a training run")
        fitted[setting] = fit(events["dur"].to_numpy(float) / 1e6)
    return fitted


def to_toml(fitted: dict[str, dict[str, Any]]) -> str:
    """Write the ``[proxy.*]`` tables of a workload file."""

    def value(item: Any) -> str:
        if isinstance(item, dict):
            return "{ " + ", ".join(f"{key} = {value(entry)}" for key, entry in item.items()) + " }"
        return f'"{item}"' if isinstance(item, str) else f"{item:.6g}"

    lines = []
    for setting, distribution in fitted.items():
        lines.append(f"[proxy.{setting}]")
        for key, item in distribution.items():
            if key == "components":
                lines += ["components = [", *(f"  {value(component)}," for component in item), "]"]
            else:
                lines.append(f"{key} = {value(item)}")
        lines.append("")
    return "\n".join(lines).rstrip()
