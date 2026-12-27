import importlib.util
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from glanced_io.config import CONFIG_DIR, Run, launchers


def new_output_dir(run: Run, kind: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return Path(run.site.output_root).absolute() / run.workload / kind / run.version / stamp


def preload_library() -> Path | None:
    spec = importlib.util.find_spec("dftracer")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for library in Path(root).glob("lib*/libdftracer_preload.so"):
            return library
    return None


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def trace_env(enabled: bool) -> dict[str, str]:
    if not enabled:
        return {"DFTRACER_ENABLE": "0"}
    library = preload_library()
    if library is None:
        warn("DFTracer is not installed here, so this run makes no traces")
        return {"DFTRACER_ENABLE": "0"}
    return {
        "DFTRACER_ENABLE": "1",
        "DFTRACER_INC_METADATA": "1",
        "LD_PRELOAD": ":".join(filter(None, [str(library), os.environ.get("LD_PRELOAD")])),
    }


def command(
    run: Run,
    module: str,
    arguments: list[str],
    *,
    traced: bool = False,
    ranks_per_node: int | None = None,
    avoid: Iterable[str] = (),
) -> list[str]:
    """Build the full command. ``env`` runs inside the launcher, so DFTracer sees only Python.

    ``avoid`` names nodes that the job must not get, for a scheduler that can choose nodes.
    """
    site = run.site
    launcher = launchers()[site.launcher]
    hosts = ",".join(avoid)
    avoid_option = launcher.get("avoid", "") if hosts else ""
    ranks = run.nodes * (ranks_per_node or site.ranks_per_node)
    settings = [f"{name}={value}" for name, value in (site.env | trace_env(traced)).items()]
    unset = [flag for name in site.unset_env for flag in ("-u", name)]
    return [
        *shlex.split(launcher["command"].format(nodes=run.nodes, ranks=ranks)),
        *shlex.split(site.launcher_options),
        *shlex.split(avoid_option.format(hosts=hosts)),
        *("env", *unset, *settings),
        # mpi4py stops all ranks when one fails. Without it, the others wait forever.
        *(sys.executable, "-m", "mpi4py", "-m", module, *arguments),
    ]


def execute(run: Run, command: list[str], output_dir: Path) -> int:
    """Run ``command``, show its output and keep a copy with a record of the run."""
    record = {
        "workload": run.workload,
        "version": run.version,
        "nodes": run.nodes,
        "commit": _commit(),
        "command": shlex.join(command),
    }
    (output_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"output: {output_dir}")
    with (output_dir / "output.log").open("w") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return process.wait()


def _commit() -> str | None:
    result = subprocess.run(
        ["git", "-C", str(CONFIG_DIR), "describe", "--always", "--dirty"], capture_output=True, text=True
    )
    return result.stdout.strip() or None
