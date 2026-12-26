import sys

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
