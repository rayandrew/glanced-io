import dataclasses
import subprocess
import sys

import pytest

from glanced_io import launch
from glanced_io.config import load_run


def test_environment_changes_stay_inside_the_launcher(monkeypatch, tmp_path):
    library = tmp_path / "libdftracer_preload.so"
    monkeypatch.setattr(launch, "preload_library", lambda: library)
    command = launch.command(load_run("sfno-lg", "tuned", "tuolumne"), "some.module", ["x"], traced=True)

    env = command.index("env")
    python = command.index(sys.executable)
    assert command[:7] == ["flux", "run", "-N", "16", "-n", "64", "--exclusive"]
    assert command[env + 1 : env + 5] == ["-u", "OMP_PLACES", "-u", "OMP_PROC_BIND"]
    assert {"DFTRACER_ENABLE=1", f"LD_PRELOAD={library}"} <= set(command[env:python])
    assert command[python + 1 :] == ["-m", "mpi4py", "-m", "some.module", "x"]


def test_no_trace_loads_no_library(monkeypatch, tmp_path):
    monkeypatch.setattr(launch, "preload_library", lambda: tmp_path / "library.so")
    command = launch.command(load_run("sfno-lg", "tuned", "tuolumne"), "some.module", [], traced=False)
    assert "DFTRACER_ENABLE=0" in command
    assert not any(item.startswith("LD_PRELOAD") for item in command)


@pytest.mark.parametrize(
    ("launcher", "option"),
    [("flux", ["--requires=-host:a1,a2"]), ("slurm", ["--exclude=a1,a2"]), ("mpirun", [])],
)
def test_each_launcher_skips_used_nodes_in_its_own_way(launcher, option):
    run = load_run("sfno-lg", "tuned", "tuolumne")
    run = dataclasses.replace(run, site=dataclasses.replace(run.site, launcher=launcher))
    plain = launch.command(run, "some.module", [])
    skipping = launch.command(run, "some.module", [], avoid=["a1", "a2"])
    assert [item for item in skipping if item not in plain] == option


def test_the_command_line_does_not_load_pytorch():
    code = "import sys, glanced_io.cli; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
