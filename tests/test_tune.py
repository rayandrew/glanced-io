import csv
import json
import sys
from pathlib import Path

import pytest
from traces import write_trace

from glanced_io import cli, launch, runs
from glanced_io.analysis.metrics import Metrics
from glanced_io.config import ConfigError, load_run, load_workload
from glanced_io.evaluate import Evaluator
from glanced_io.tune import search, smallest_subset

SWEEPS = Path(__file__).parents[1] / "results" / "paper" / "proxy-sweeps.csv"


def test_search_finds_the_tuned_settings_of_the_paper():
    """The paper changed one setting at a time, so its result for the last changed setting is the answer."""
    with SWEEPS.open() as file:
        measured = {
            (row["setting"], row["value"]): Metrics(
                float(row["throughput_samples_per_s"]), float(row["bandwidth_MB_per_s"])
            )
            for row in csv.DictReader(file)
            if row["workload"] == "sfno-lg"
        }
    defaults = {"num_workers": 8, "prefetch_factor": 2, "layout": "variables", "stripe": None}

    def evaluate(settings):
        changed = [name for name in defaults if settings[name] != defaults[name]]
        name = changed[-1] if changed else "num_workers"
        return measured[name, str(settings[name])]

    workload = load_workload("sfno-lg")
    space = {name: values for name, values in workload["tune"].items() if name != "num_files"}
    best = search(space, defaults, evaluate, priority=0.95)
    assert best == {name: workload["tuned"][name] for name in defaults}


def test_search_can_stop_at_the_first_setting_without_a_gain():
    def evaluate(settings):
        return Metrics(10 * settings["b"] - settings["a"], 1)

    space, start = {"a": [1, 2], "b": [1, 2]}, {"a": 0, "b": 0}
    assert search(space, start, evaluate, 0.95) == {"a": 0, "b": 2}
    assert search(space, start, evaluate, 0.95, stop_early=True) == start


def test_an_unknown_setting_stops_before_the_first_run(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["glanced-io", "tune", "sfno-lg", "optimized", "--values", "wrokers=[1]"]
    )
    assert cli.main() == 2
    assert "cannot tune wrokers" in capsys.readouterr().err


def test_subset_is_the_last_half_above_the_threshold():
    speeds = {100: 100, 52: 95, 28: 91, 16: 50}
    assert smallest_subset(100, lambda files: Metrics(speeds[files], speeds[files]), 90, multiple=4) == 28


@pytest.fixture
def cluster(monkeypatch, tmp_path):
    """A site that gives the first free nodes, as Flux does. Return the command and nodes of each run."""
    monkeypatch.setenv("USER", "someone")
    started = []

    def execute(run, command, output_dir):
        avoid = next((item for item in command if item.startswith("--requires=")), "").split(":")[-1]
        hosts = [name for name in (f"node{i}" for i in range(9)) if name not in avoid.split(",")][: run.nodes]
        started.append((command, hosts))
        (output_dir / "run.json").touch()
        events = [
            ("epoch.block", 1000, 100),
            ("compute", 1001, 1),
            ("read", 1010, 1, 5),
            ("read", 1020, 1, 5),
        ]
        for host in hosts:
            write_trace(output_dir, events, host)
        workload = (output_dir / "dlio" / "workload" / "run.yaml").read_text()
        if "generate_data: true" in workload:
            for index in range(4):
                (Path(run.site.data_root) / "proxy" / "era5-lg-4" / "train" / f"{index}.h5").touch()
        return 0

    monkeypatch.setattr(launch, "execute", execute)
    return started


def _run(tmp_path, **overrides):
    run = load_run("sfno-lg", "optimized", "tuolumne", 2, overrides)
    folders = {"data_root": str(tmp_path / "data"), "output_root": str(tmp_path / "runs")}
    for name, value in folders.items():
        object.__setattr__(run.site, name, value)
    return run


def test_each_run_gets_nodes_that_did_not_touch_the_data(cluster, tmp_path, capfd):
    Evaluator(tmp_path / "one.json")(_run(tmp_path, num_workers=1), 4)
    Evaluator(tmp_path / "two.json")(_run(tmp_path, num_workers=2), 4)

    writer, first, second = [hosts for _, hosts in cluster]
    assert (writer, first, second) == (["node0", "node1"], ["node2", "node3"], ["node4", "node5"])
    assert "in memory" not in capfd.readouterr().err


def test_a_finished_run_is_not_repeated(cluster, tmp_path):
    journal = tmp_path / "tune.json"
    first = Evaluator(journal)(_run(tmp_path), 4)
    count = len(cluster)
    assert Evaluator(journal)(_run(tmp_path), 4) == first
    assert len(cluster) == count


def test_a_result_from_used_nodes_does_not_count_later(cluster, tmp_path):
    journal, run = tmp_path / "tune.json", _run(tmp_path)
    warm = Evaluator(journal, reuse_nodes=True)
    warm(run, 4)
    count = len(cluster)
    warm(run, 4)
    Evaluator(journal, reuse_nodes=True)(run, 4)
    assert len(cluster) == count
    Evaluator(journal)(run, 4)
    assert len(cluster) == count + 1


def test_a_change_of_the_ranks_needs_a_new_run(cluster, tmp_path):
    evaluate = Evaluator(tmp_path / "tune.json")
    evaluate(_run(tmp_path), 4)
    count = len(cluster)
    run = _run(tmp_path)
    object.__setattr__(run.site, "ranks_per_node", 2)
    evaluate(run, 4)
    assert len(cluster) == count + 1


def test_a_node_without_traces_gives_a_warning(cluster, monkeypatch, tmp_path, capfd):
    works = launch.execute

    def execute(run, command, output_dir):
        status = works(run, command, output_dir)
        next(output_dir.glob("*.pfw.gz")).unlink()
        return status

    monkeypatch.setattr(launch, "execute", execute)
    Evaluator(tmp_path / "tune.json")(_run(tmp_path), 4)
    assert "name 1 of 2 nodes" in capfd.readouterr().err


def test_used_nodes_give_a_warning(cluster, tmp_path, capfd):
    evaluate = Evaluator(tmp_path / "tune.json", reuse_nodes=True)
    evaluate(_run(tmp_path), 4)
    assert not any(item.startswith("--requires=") for command, _ in cluster for item in command)
    assert "2 of 2 nodes can have this data in memory" in capfd.readouterr().err


def test_nodes_of_a_search_at_the_same_time_give_a_warning(cluster, monkeypatch, tmp_path, capfd):
    evaluate, journal = Evaluator(tmp_path / "one.json"), tmp_path / "two.json"
    evaluate(_run(tmp_path), 4)
    works = launch.execute

    def execute(run, command, output_dir):
        monkeypatch.setattr(launch, "execute", works)
        Evaluator(journal)(_run(tmp_path, num_workers=1), 4)
        return works(run, command, output_dir)

    monkeypatch.setattr(launch, "execute", execute)
    evaluate(_run(tmp_path, num_workers=2), 4)
    assert "2 of 2 nodes can have this data in memory" in capfd.readouterr().err
    assert [result["fresh_nodes"] for result in evaluate.results] == [True, False]


def test_a_failed_run_also_uses_up_its_nodes(cluster, monkeypatch, tmp_path, capfd):
    evaluate = Evaluator(tmp_path / "tune.json")
    evaluate(_run(tmp_path), 4)
    works = launch.execute

    def execute(run, command, output_dir):
        works(run, command, output_dir)
        next(output_dir.glob("*.pfw.gz")).unlink()
        return 3

    monkeypatch.setattr(launch, "execute", execute)
    with pytest.raises(runs.RunFailed, match="status 3"):
        evaluate(_run(tmp_path, num_workers=1), 4)
    history = (tmp_path / "runs" / "nodes.jsonl").read_text().splitlines()
    assert [len(json.loads(line)["hosts"]) for line in history] == [2, 2, 1]
    assert "name 1 of 2 nodes" in capfd.readouterr().err


def test_a_run_that_did_not_start_gives_no_node_warning(cluster, tmp_path, capfd):
    with pytest.raises(ConfigError, match="expected a stripe"):
        Evaluator(tmp_path / "tune.json")(_run(tmp_path, stripe="wide"), 4)
    assert "nodes" not in capfd.readouterr().err


@pytest.mark.parametrize("written", [0, 1])
def test_data_that_another_job_writes_is_refused(cluster, tmp_path, written):
    train = tmp_path / "data" / "proxy" / "era5-lg-4" / "train"
    train.mkdir(parents=True)
    for index in range(written):
        (train / f"{index}.h5").touch()
    with pytest.raises(ConfigError, match=f"{written} of 4 files"):
        Evaluator(tmp_path / "tune.json")(_run(tmp_path), 4)
    assert not cluster
