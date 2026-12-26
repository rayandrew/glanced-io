import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SMALL_MODELS = {
    "sfno": {"name": "sfno", "embed_dim": 16, "num_layers": 2, "scale_factor": 2},
    "stormer": {
        "name": "stormer",
        "hidden_size": 32,
        "patch_size": 8,
        "depth": 2,
        "num_heads": 4,
        "mlp_ratio": 4.0,
    },
}


def run_cli(cwd: Path, *arguments: str) -> str:
    """Run the CLI in ``cwd`` and return its output."""
    result = subprocess.run(
        [sys.executable, "-m", "glanced_io.cli", *arguments, "--site", "local", "--nodes", "1"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def run_folder(output: str) -> Path:
    return Path(next(line for line in output.splitlines() if line.startswith("output: "))[8:])


def small_model(name: str) -> str:
    return f"model={json.dumps(SMALL_MODELS[name])}"


@pytest.fixture(scope="session")
def workspace(tmp_path_factory) -> Path:
    """A folder with two small random datasets, one for each layout."""
    if not shutil.which("mpirun"):
        pytest.skip("needs mpirun")
    folder = tmp_path_factory.mktemp("workspace")
    for layout in ("variables", "single"):
        settings = ("--set", f"layout={layout}", "--set", f"data_dir=data/{layout}")
        run_cli(folder, "data", "sfno-sm", "optimized", "--max-files", "24", *settings)
    return folder
