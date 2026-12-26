"""Real runs of two MPI ranks on the CPU, with small models and small data."""

import json

import h5py
import pytest
import yaml
from conftest import run_cli, run_folder, small_model

from glanced_io.data.era5 import TRAINING_VARIABLES


@pytest.mark.parametrize(
    ("workload", "version", "layout", "workers"),
    [
        ("sfno-sm", "original", "variables", 2),
        ("sfno-sm", "optimized", "variables", 0),
        ("sfno-sm", "tuned", "single", 2),
        ("stormer-sm", "original", "variables", 0),
        ("stormer-sm", "tuned", "variables", 2),
    ],
)
def test_training(workspace, workload, version, layout, workers):
    output = run_cli(
        workspace,
        *("run", workload, version, "--epochs", "2", "--max-steps", "4"),
        *("--set", small_model(workload.split("-")[0])),
        *("--set", f"layout={layout}", "--set", f"data_dir=data/{layout}", "--set", f"num_workers={workers}"),
    )
    folder = run_folder(output)
    epochs = json.loads((folder / "epochs.json").read_text())
    assert [(record["epoch"], record["steps"]) for record in epochs] == [(1, 4), (2, 4)]
    assert "epoch 2/2 step 4/4" in (folder / "output.log").read_text()
    assert "Traceback" not in output


def test_real_files_become_the_single_layout(workspace):
    source = workspace / "data" / "variables"
    target = workspace / "data" / "converted"
    settings = ("--set", "layout=single", "--set", f"data_dir={target}")
    run_cli(workspace, "data", "sfno-sm", "optimized", "--source", str(source), "--max-files", "2", *settings)
    name = "train/1979_0001.h5"
    with h5py.File(source / name) as old, h5py.File(target / name) as new:
        assert (new["data"][3] == old[TRAINING_VARIABLES[3]][:]).all()


def test_sweep_starts_one_run_for_each_value(workspace):
    output = run_cli(workspace, "sweep", "sfno-sm", "tuned", "num_workers", "1", "3", "--proxy", "--dry-run")
    assert output.count("dlio_benchmark.main") == 2


def test_one_failed_rank_stops_the_run(workspace):
    with pytest.raises(AssertionError, match="already has files"):
        run_cli(workspace, *("data", "sfno-sm", "optimized", "--set", "data_dir=data/variables"))


@pytest.mark.parametrize("layout", ["variables", "single"])
def test_proxy(workspace, layout):
    pytest.importorskip("dlio_benchmark")
    arguments = (
        "proxy",
        "sfno-sm",
        "tuned",
        "--num-files",
        "8",
        "--epochs",
        "2",
        "--set",
        f"layout={layout}",
    )
    run_cli(workspace, *arguments, "--generate")
    folder = run_folder(run_cli(workspace, *arguments, "--set", "num_workers=2"))
    settings = yaml.safe_load((folder / "dlio" / "workload" / "run.yaml").read_text())
    assert settings["reader"]["prefetch_size"] == 2 * 608
    assert json.loads((folder / "summary.json").read_text())["num_accelerators"] == 2
