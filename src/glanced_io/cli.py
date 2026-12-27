import argparse
import io
import json
import os
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from glanced_io import config, runs
from glanced_io.analysis import metrics
from glanced_io.analysis.traces import TraceError, summarize
from glanced_io.evaluate import Evaluator
from glanced_io.tune import search, smallest_subset


def _setting(text: str) -> tuple[str, Any]:
    name, separator, value = text.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got '{text}'")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def _values(text: str) -> tuple[str, list[Any]]:
    name, values = _setting(text)
    if not isinstance(values, list):
        raise argparse.ArgumentTypeError(f"expected a list such as {name}=[1,2], got '{text}'")
    return name, values


def _load(args: argparse.Namespace, **extra: Any) -> config.Run:
    options = {name: getattr(args, name, None) for name in ("epochs", "max_steps", "years")}
    overrides = {name: value for name, value in options.items() if value is not None}
    return config.load_run(
        args.workload, args.version, args.site, args.nodes, overrides | dict(args.set) | extra
    )


def _start(args: argparse.Namespace, job: runs.Job, start: Callable[[runs.Job], Any] = runs.Job.start) -> int:
    if args.dry_run:
        print(shlex.join(job.command()))
    else:
        start(job)
    return 0


def list_workloads(args: argparse.Namespace) -> int:
    for name in config.names("workloads"):
        spec = config.load_workload(name)
        print(f"{name:12} {spec['nodes']:3} nodes  {spec['description']}")
    print(f"\nversions: {', '.join(config.versions())}\nsites: {', '.join(config.names('sites'))}")
    return 0


def run_training(args: argparse.Namespace) -> int:
    return _start(args, runs.training(_load(args), args.trace), runs.FreshNodes(reuse=True).start)


def run_proxy(args: argparse.Namespace) -> int:
    job = runs.proxy(_load(args), args.num_files, args.generate, args.trace)
    return _start(args, job, runs.FreshNodes(reuse=True).start)


def make_data(args: argparse.Namespace) -> int:
    return _start(args, runs.data(_load(args), args.source, args.max_files))


def sweep(args: argparse.Namespace) -> int:
    nodes = runs.FreshNodes(args.reuse_nodes)
    for value in args.values:
        name, parsed = _setting(f"{args.setting}={value}")
        run = _load(args, **{name: parsed})
        print(f"{name} = {value}")
        job = (
            runs.proxy(run, args.num_files, traced=args.trace)
            if args.proxy
            else runs.training(run, args.trace)
        )
        _start(args, job, nodes.start)
    return 0


def _evaluator(args: argparse.Namespace, run: config.Run) -> Evaluator:
    return Evaluator(Path(run.site.output_root) / run.workload / "tune.json", args.reuse_nodes)


def tune(args: argparse.Namespace) -> int:
    run = _load(args)
    stages = dict(run.spec["tune"])
    default_files = stages.pop("num_files")
    num_files = args.num_files or default_files
    stages |= dict(args.values)
    defaults = vars(run.train_config(Path()))
    if unknown := stages.keys() - defaults.keys():
        raise config.ConfigError(f"cannot tune {', '.join(sorted(unknown))}")
    start = {name: defaults[name] for name in stages}
    if args.dry_run:
        for name, values in stages.items():
            print(f"{name}: {', '.join(map(str, values))}")
        return _start(args, runs.proxy(run, num_files))
    evaluator = _evaluator(args, run)
    best = search(
        stages,
        start,
        lambda settings: evaluator(_load(args, **settings), num_files),
        args.priority,
        args.stop_early,
    )
    chosen = " ".join(f"--set {name}={value}" for name, value in best.items() if value is not None)
    print(f"\nbest: {chosen}\nresults: {evaluator.journal}")
    return 0


def subset(args: argparse.Namespace) -> int:
    run = _load(args)
    num_files = args.num_files or run.spec["proxy"]["num_files"]
    if args.dry_run:
        return _start(args, runs.proxy(run, num_files))
    evaluator = _evaluator(args, run)
    ranks = run.nodes * run.site.ranks_per_node
    smallest = smallest_subset(num_files, lambda files: evaluator(run, files), args.threshold, ranks)
    print(f"\nsmallest: --num-files {smallest}\nresults: {evaluator.journal}")
    return 0


def analyze(args: argparse.Namespace) -> int:
    print(f"{metrics.table([args.run_dir])}\n\n{summarize(args.run_dir, args.top)}")
    return 0


def compare(args: argparse.Namespace) -> int:
    print(metrics.table([args.baseline, *args.run_dirs]))
    return 0


def show_fit(args: argparse.Namespace) -> int:
    from glanced_io.analysis.fit import fit_run, to_toml

    print(to_toml(fit_run(args.run_dir)))
    return 0


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("workload", help="a name from 'glanced-io list'")
    common.add_argument("version", help="original, optimized or tuned")
    common.add_argument(
        "--site",
        default=os.environ.get("GLANCED_IO_SITE", "local"),
        help="a file in configs/sites (default: $GLANCED_IO_SITE or local)",
    )
    common.add_argument("--nodes", type=int, help="default: the workload's node count")
    common.add_argument("--years", type=int, nargs="+", help="use only these years")
    common.add_argument(
        "--set", type=_setting, action="append", default=[], metavar="NAME=VALUE", help="change one setting"
    )
    common.add_argument("--dry-run", action="store_true", help="print the command and stop")

    length = argparse.ArgumentParser(add_help=False)
    length.add_argument("--epochs", type=int)
    length.add_argument("--max-steps", type=int, help="stop each epoch after this many steps")

    training = argparse.ArgumentParser(add_help=False, parents=[length])
    training.add_argument("--no-trace", dest="trace", action="store_false", help="run without DFTracer")

    files = argparse.ArgumentParser(add_help=False)
    files.add_argument("--num-files", type=int, help="use only this many proxy files")

    fresh = argparse.ArgumentParser(add_help=False)
    fresh.add_argument(
        "--reuse-nodes",
        action="store_true",
        help="allow nodes that already read the same files, which can make a run look too fast",
    )

    run_dir = argparse.ArgumentParser(add_help=False)
    run_dir.add_argument("run_dir", type=Path, help="a folder with .pfw.gz trace files")

    parser = argparse.ArgumentParser(prog="glanced-io", description="Tune I/O of weather model training.")
    commands = parser.add_subparsers(required=True)

    def add(name: str, action, summary: str, *parents: argparse.ArgumentParser, **options):
        command = commands.add_parser(name, help=summary, description=summary, parents=parents, **options)
        command.set_defaults(action=action)
        return command

    add("list", list_workloads, "show workloads, versions and sites")
    data = add("data", make_data, "write the training data", common)
    data.add_argument("--source", help="convert per-variable ERA5 files from this folder")
    data.add_argument("--max-files", type=int, help="write only the first files")
    add("run", run_training, "train a model", common, training)
    proxy = add("proxy", run_proxy, "run the I/O without a GPU, with DLIO", common, training, files)
    proxy.add_argument("--generate", action="store_true", help="write the proxy data and stop")
    sweeper = add("sweep", sweep, "run once for each value of a setting", common, training, files, fresh)
    sweeper.add_argument("setting", help="such as num_workers")
    sweeper.add_argument("values", nargs="+")
    sweeper.add_argument("--proxy", action="store_true", help="use the proxy in place of training")
    tuner = add("tune", tune, "find the best settings, one setting at a time", common, length, files, fresh)
    tuner.add_argument(
        "--priority",
        type=float,
        default=0.95,
        help="weight of throughput, from 0 to 1. Bandwidth gets the rest (default: %(default)s)",
    )
    tuner.add_argument("--stop-early", action="store_true", help="stop at the first setting without a gain")
    tuner.add_argument(
        "--values",
        type=_values,
        action="append",
        default=[],
        metavar="NAME=[...]",
        help="try these values of a setting in place of the ones in the workload file",
    )
    halver = add(
        "subset", subset, "find the smallest dataset that acts the same", common, length, files, fresh
    )
    halver.add_argument("--threshold", type=float, default=90, help="lowest fidelity in %% (default: 90)")
    analyzer = add("analyze", analyze, "show the metrics and the events of a run", run_dir, aliases=["stats"])
    analyzer.add_argument("--top", type=int, default=20)
    comparer = add("compare", compare, "show how close runs are to a baseline")
    comparer.add_argument("baseline", type=Path)
    comparer.add_argument("run_dirs", type=Path, nargs="+")
    add("fit", show_fit, "turn the step times of a training run into proxy settings", run_dir)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        return args.action(args)
    except (config.ConfigError, TraceError, FileNotFoundError, FileExistsError, runs.RunFailed) as error:
        print(f"error: {error}", file=sys.stderr)
        return getattr(error, "status", 2)


if __name__ == "__main__":
    sys.exit(main())
