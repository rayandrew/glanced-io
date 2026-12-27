"""Settings from ``configs/``: a workload, a version of it and a site make one run."""

import json
import os
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, Self

from glanced_io.data.era5 import INTERVALS

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

Pipeline = Literal["original", "optimized"]
Layout = Literal["variables", "single"]


class ConfigError(ValueError):
    pass


class JsonConfig:
    """Dataclass that a launcher writes to a file and each rank reads back."""

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> Self:
        unknown = values.keys() - {item.name for item in fields(cls)}
        if unknown:
            raise ConfigError(f"unknown {cls.__name__} settings: {', '.join(sorted(unknown))}")
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")


@dataclass(frozen=True, kw_only=True)
class TrainConfig(JsonConfig):
    size: str
    model: dict[str, Any]
    data_dir: str
    output_dir: str

    pipeline: Pipeline
    layout: Layout = "variables"
    stripe: str | None = None
    num_workers: int = 8
    prefetch_factor: int = 2

    years: list[int] = field(default_factory=list)
    intervals: list[int] = field(default_factory=lambda: list(INTERVALS))
    epochs: int = 5
    max_steps: int = -1
    accumulate_grad_batches: int = 1
    seed: int = 42

    lr: float = 5e-4
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    weight_decay: float = 1e-5
    warmup_epochs: int = 10
    warmup_start_lr: float = 1e-8
    eta_min: float = 1e-8

    device: Literal["cuda", "cpu"] = "cuda"
    precision: Literal["bf16", "16", "32"] = "bf16"
    hostname_suffix: str = ""

    def __post_init__(self):
        if self.layout == "single" and self.pipeline == "original":
            raise ConfigError("the original pipeline reads only the 'variables' layout")


@dataclass(frozen=True, kw_only=True)
class DataConfig(JsonConfig):
    size: str
    data_dir: str
    output_dir: str
    layout: Layout
    training_variables_only: bool
    years: list[int]
    intervals: list[int]
    seed: int
    max_files: int | None = None
    source: str | None = None
    stripe: str | None = None


@dataclass(frozen=True, kw_only=True)
class Site(JsonConfig):
    launcher: str
    ranks_per_node: int
    data_root: str
    output_root: str
    launcher_options: str = ""
    data_ranks_per_node: int = 1
    max_nodes: int | None = None
    env: dict[str, str] = field(default_factory=dict)
    unset_env: list[str] = field(default_factory=list)
    train: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Run:
    workload: str
    version: str
    nodes: int
    site: Site
    spec: dict[str, Any]
    train: dict[str, Any]

    @property
    def data_dir(self) -> Path:
        layout = self.train.get("layout")
        parts = [
            "era5",
            self.train["size"],
            layout if layout != "variables" else None,
            self.train.get("stripe"),
        ]
        return Path(self.site.data_root) / "-".join(filter(None, parts))

    def train_config(self, output_dir: Path) -> TrainConfig:
        return TrainConfig.from_dict(
            {"data_dir": str(self.data_dir), **self.train, "output_dir": str(output_dir)}
        )

    def data_config(self, output_dir: Path, source: str | None, max_files: int | None) -> DataConfig:
        train = self.train_config(output_dir)
        return DataConfig(
            size=train.size,
            data_dir=train.data_dir,
            output_dir=str(output_dir),
            layout=train.layout,
            training_variables_only=train.stripe is not None,
            years=train.years,
            intervals=train.intervals,
            seed=train.seed,
            max_files=max_files,
            source=source,
            stripe=train.stripe,
        )


def names(kind: str) -> list[str]:
    return sorted(path.stem for path in (CONFIG_DIR / kind).glob("*.toml"))


def versions() -> dict[str, dict[str, Any]]:
    return _read(CONFIG_DIR / "versions.toml")


def launchers() -> dict[str, dict[str, str]]:
    return _read(CONFIG_DIR / "launchers.toml")


def load_workload(name: str) -> dict[str, Any]:
    return _load("workloads", name)


def load_run(
    workload: str,
    version: str,
    site_name: str,
    nodes: int | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Run:
    spec = load_workload(workload)
    site = Site.from_dict(_expand(_load("sites", site_name)))
    known = versions()
    _check("version", version, known)
    _check("launcher", site.launcher, launchers())
    train = {
        "size": spec["size"],
        "model": spec["model"],
        **spec.get("train", {}),
        **known[version],
        **(spec["tuned"] if version == "tuned" else {}),
        **site.train,
        **(overrides or {}),
    }
    nodes = nodes or min(spec["nodes"], site.max_nodes or spec["nodes"])
    return Run(workload, version, nodes, site, spec, train)


def _check(kind: str, name: str, known: Iterable[str]) -> None:
    if name not in known:
        raise ConfigError(f"unknown {kind} '{name}', expected one of: {', '.join(known)}")


def _load(kind: str, name: str) -> dict[str, Any]:
    if name not in names(kind):
        raise ConfigError(f"no '{name}' in configs/{kind}, expected one of: {', '.join(names(kind))}")
    return _read(CONFIG_DIR / kind / f"{name}.toml")


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value
